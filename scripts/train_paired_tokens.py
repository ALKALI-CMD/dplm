"""Run the official DPLM-2 task on prejoined amino acid and structure token streams.

Use pair_structure_tokens.py for the input format. Launch with torchrun on
eight GPUs across one or more workers for the upstream README budget (8192
positions/device, no gradient accumulation). No structure decoder is consulted
at fit time. Restore the checkpoint on the same sequence-only base, never on
another codebook.
"""

import argparse
import json
import os
import time
from pathlib import Path

import hydra
import pytorch_lightning as pl
import numpy as np
import pandas as pd
import torch
from pytorch_lightning.loggers import CSVLogger
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from byprot.datamodules.dataset.tokenized_protein import setup_dataloader
from byprot.datamodules.tokenized_protein_datamodule import length_cropping
from byprot.tasks.lm.dplm2 import DPLM2TrainingTask
from pair_structure_tokens import digest


def config(weights, max_steps, max_tokens=8192, seed=None, data=None, output=None):
    """Compose train.py's defaults and CLI overrides, then bind the local artifacts."""
    root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
    os.environ.setdefault("PROJECT_ROOT", str(root))
    overrides = [
        "experiment=dplm2/dplm2_650m", "name=dplm2_650m",
        f"datamodule.max_tokens={max_tokens}", "trainer.accumulate_grad_batches=1",
        f"trainer.max_steps={max_steps}",
    ]
    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(root / "configs")):
        cfg = hydra.compose(config_name="config.yaml", overrides=overrides)
    if seed is not None:
        cfg.seed = cfg.train.seed = seed
    if output is not None:
        cfg.paths.log_dir = cfg.paths.ckpt_dir = str(output)
    cfg.datamodule.data_dir = str(data) if data is not None else None
    cfg.datamodule.csv_file = None
    cfg.datamodule.vocab_file = str(weights / "dplm2_650m")
    if data is not None:
        manifest = json.loads((data / "manifest.json").read_text())
        cfg.datamodule.struct_vocab_size = manifest.get("codes", 8192)
        if cfg.datamodule.struct_vocab_size != 8192:
            if digest(data / "vocab.txt") != manifest["vocab_sha256"]:
                raise ValueError("Paired vocabulary checksum mismatch")
            cfg.datamodule.vocab_file = str(data)
    cfg.model.net.name = cfg.model.net.pretrained_model_name_or_path = str(weights / "dplm_650m")
    cfg.model.struct_tokenizer.exp_path = ""
    OmegaConf.resolve(cfg)
    return cfg


def task_from_config(cfg):
    options = OmegaConf.to_container(cfg.task, resolve=True)
    options.pop("_target_")
    return PairedTask(model=OmegaConf.create(cfg.model), **OmegaConf.create(options))


class PackedPairs(Dataset):
    """Use the upstream crop distribution with one shared offset per pair."""

    def __init__(self, folder, split, model):
        path = folder / f"{split}.pt"
        manifest = json.loads((folder / "manifest.json").read_text())
        info = manifest[split]
        codes = manifest.get("codes", 8192)
        if digest(path) != info["sha256"]:
            raise ValueError("Input checksum mismatch")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        self.lengths = raw["lengths"].numpy().astype(np.int64)
        self.offsets = np.cumsum(self.lengths) - self.lengths
        self.aa = raw["aa"].numpy()
        self.struct = raw["ids"].numpy()
        self.pad = model.pad_id
        self.bos = (model.struct_bos_id, model.aa_bos_id)
        self.eos = (model.struct_eos_id, model.aa_eos_id)
        tokens = model.tokenizer._token_to_id
        self.shift = tokens["0000"]
        if self.shift != 36 or model.struct_mask_id != self.shift + codes or len(model.tokenizer) != codes + 37:
            raise ValueError("Model and paired data have different structure vocabularies")
        if any(tokens[f"{i:04d}"] != self.shift + i for i in range(codes)):
            raise ValueError("Expected a contiguous structure vocabulary")
        self.mapping = np.full(256, -1, dtype=np.int16)
        for letter in "ACDEFGHIKLMNPQRSTVWY":
            self.mapping[ord(letter)] = tokens[letter]
        if self.lengths.sum() != len(self.aa) or len(self.aa) != len(self.struct):
            raise ValueError("Input residue counts disagree")
        if (self.mapping[np.unique(self.aa)] < 0).any() or self.struct.min() < 0 or self.struct.max() >= codes:
            raise ValueError("Input code out of range")
        self.reset()

    def reset(self, epoch=None, min_length=60):
        self.sizes = self.lengths
        if epoch is not None:
            frame = length_cropping(pd.DataFrame(dict(length=self.lengths)), epoch, min_length)
            self.sizes = frame["length"].to_numpy()

    def get_metadata_lens(self):
        return self.sizes.tolist()

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        return int(index)

    def collate(self, indices):
        lens = self.sizes[indices]
        matrix = np.full((2, len(indices), int(lens.max()) + 2), self.pad, dtype=np.int64)
        matrix[:, :, 0] = np.array(self.bos)[:, None]
        for i, (index, size) in enumerate(zip(indices, lens)):
            # Match TokenizedProteinDataset.__getitem__ in the seeded worker,
            # including an independent start when a batch is repeated by DDP.
            extra = self.lengths[index] - size
            start = self.offsets[index] + (np.random.choice(extra) if extra > 0 else 0)
            view = slice(start, start + size)
            matrix[0, i, 1:size + 1] = self.struct[view] + self.shift
            matrix[1, i, 1:size + 1] = self.mapping[self.aa[view]]
            matrix[:, i, size + 1] = self.eos
        return {
            name: {"targets": torch.from_numpy(row), "attention_mask": torch.from_numpy(row != self.pad)}
            for name, row in zip(("struct_tokens", "aatype_tokens"), matrix)
        }


class PairedData(pl.LightningDataModule):
    def __init__(self, folder, options):
        super().__init__()
        self.folder, self.options = folder, options
        if options.cluster_training or options.struct_vocab_size not in (4096, 8192):
            raise ValueError("Expected individual chains and a 4k or 8k structure vocabulary")

    def setup(self, stage):
        model = self.trainer.lightning_module.model
        self.train = PackedPairs(self.folder, "train", model)
        self.dev = PackedPairs(self.folder, "dev", model)
        if max(self.train.lengths.max(), self.dev.lengths.max()) > self.options.max_len:
            raise ValueError("Input exceeds the configured crop limit")

    def loader(self, dataset, epoch=0, max_batch_size=100):
        loader = setup_dataloader(
            dataset, max_tokens=self.options.max_tokens, num_workers=self.options.num_workers,
            max_len=self.options.max_len, max_batch_size=max_batch_size, epoch=epoch,
        )
        # No conversion of pre-encoded integers to strings and back.
        loader.collate_fn = dataset.collate
        return loader

    def train_dataloader(self):
        epoch = self.trainer.current_epoch
        self.train.reset(epoch if self.options.length_crop else None, self.options.min_crop_length)
        return self.loader(self.train, epoch=epoch, max_batch_size=800)

    def val_dataloader(self):
        return self.loader(self.dev)


class PairedTask(DPLM2TrainingTask):
    """Keep upstream masking, joint training step, validation and learning rate."""

    def on_before_optimizer_step(self, optimizer):
        # Avoid logging a separate gradient norm for every weight on rank zero.
        pass

    def on_save_checkpoint(self, checkpoint):
        # The frozen base is always loaded from the same local model directory.
        names = {name for name, p in self.named_parameters() if p.requires_grad}
        checkpoint["state_dict"] = {name: value for name, value in checkpoint["state_dict"].items()
                                    if name in names}
        if checkpoint["state_dict"].keys() != names:
            raise ValueError("Incomplete trainable parameter state")

    def on_load_checkpoint(self, checkpoint):
        names = {name for name, p in self.named_parameters() if p.requires_grad}
        if checkpoint["state_dict"].keys() != names:
            raise ValueError("Incompatible trainable parameter state")
        checkpoint["state_dict"] = {**self.state_dict(), **checkpoint["state_dict"]}


class Progress(pl.Callback):
    def __init__(self):
        self.start = time.monotonic()

    def report(self, trainer, stage):
        if not trainer.is_global_zero:
            return
        keys = ("lr", "train/struct/constant_diff_loss", "train/struct/index_accuracy",
                "val/loss", "val/struct_loss", "val/struct_index_accuracy")
        metrics = trainer.callback_metrics
        # The upstream checkpoint callback installs a null score before validation.
        row = {k: float(metrics[k]) for k in keys if metrics.get(k) is not None}
        row.update(stage=stage, step=trainer.global_step, epoch=trainer.current_epoch + 1,
                   batches=None if trainer.sanity_checking else trainer.num_training_batches,
                   elapsed=round(time.monotonic() - self.start, 2))
        if torch.cuda.is_available():
            row["peak_bytes"] = torch.cuda.max_memory_allocated()
        print(json.dumps(row), flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step in (1, 10) or trainer.global_step % 100 == 0:
            self.report(trainer, "train")

    def on_validation_end(self, trainer, pl_module):
        self.report(trainer, "sanity" if trainer.sanity_checking else "dev")


def configure_workers(cfg, environment, expected_tokens):
    """Lightning counts local devices, whereas the token budget uses all ranks."""
    world = int(environment["WORLD_SIZE"])
    local = int(environment.get("LOCAL_WORLD_SIZE", world))
    if local < 1 or world < 1 or world % local:
        raise ValueError("Expected the same positive number of processes on each worker")
    cfg.trainer.devices = local
    cfg.trainer.num_nodes = world // local
    budget = world * cfg.datamodule.max_tokens * cfg.trainer.accumulate_grad_batches
    if expected_tokens is not None and budget != expected_tokens:
        raise ValueError(f"Expected {expected_tokens} positions per step, got {budget}")
    return budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--expected-global-tokens", type=int)
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    cfg = config(args.weights.resolve(), args.steps, args.max_tokens, args.seed,
                 args.data.resolve(), output)
    budget = configure_workers(cfg, os.environ, args.expected_global_tokens)
    cfg.trainer.enable_progress_bar = False
    OmegaConf.update(cfg, "trainer.max_time", {"seconds": int(args.hours * 3600)}, force_add=True)
    cfg.train.ckpt_path = str(args.resume) if args.resume else None
    pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    task = task_from_config(cfg)
    data = PairedData(args.data, cfg.datamodule)
    if int(os.environ.get("RANK", 0)) == 0:
        output.mkdir(parents=True, exist_ok=bool(args.resume))
        OmegaConf.save(cfg, output / "settings.yaml")
        print("positions per update (budget)", budget, "seed", cfg.seed,
              "workers", cfg.trainer.num_nodes, "devices per worker", cfg.trainer.devices, flush=True)
        print("trainable", sum(p.numel() for p in task.parameters() if p.requires_grad), flush=True)
    best = hydra.utils.instantiate(cfg.callbacks.model_checkpoint)
    stop = hydra.utils.instantiate(cfg.callbacks.early_stopping)
    trainer = hydra.utils.instantiate(
        cfg.trainer, callbacks=[Progress(), stop, best], enable_model_summary=False,
        logger=CSVLogger(str(output), name="metrics", version="training", flush_logs_every_n_steps=1),
        _convert_="partial",
    )
    trainer.fit(task, datamodule=data, ckpt_path=args.resume)
    if trainer.is_global_zero:
        result = dict(step=trainer.global_step, best=str(best.best_model_path), last=best.last_model_path,
                      score=float(best.best_model_score), plateau=bool(stop.stopped_epoch))
        (output / "finished.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)


if __name__ == "__main__":
    main()
