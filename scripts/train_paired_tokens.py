"""Run the official DPLM-2 task on prejoined amino acid and 8192-code streams.

Use pair_structure_tokens.py for the input format. No structure decoder is
consulted at fit time. The small best checkpoint must be restored on the same
sequence-only base, never on a pretrained model for another codebook.
"""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import pytorch_lightning as pl
import numpy as np
import pandas as pd
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from byprot.datamodules.dataset.tokenized_protein import ApproxBatchSampler, SortishSampler
from byprot.datamodules.tokenized_protein_datamodule import length_cropping
from byprot.tasks.lm.dplm2 import DPLM2TrainingTask
from byprot.utils.lr_scheduler import get_scheduler
from pair_structure_tokens import digest


def config(weights, max_steps):
    """Keep the upstream model, optimizer hyperparameters and loss settings."""
    path = Path(__file__).resolve().parents[1] / "configs/experiment/dplm2/dplm2_650m.yaml"
    cfg = OmegaConf.load(path)
    cfg.datamodule.vocab_file = str(weights / "dplm2_650m")
    cfg.datamodule.data_dir = None
    cfg.model.net.name = cfg.model.net.pretrained_model_name_or_path = str(weights / "dplm_650m")
    cfg.model.struct_tokenizer.exp_path = ""
    cfg.trainer.max_steps = max_steps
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
        info = json.loads((folder / "manifest.json").read_text())[split]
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
        if any(tokens[f"{i:04d}"] != self.shift + i for i in range(8192)):
            raise ValueError("Expected sequential 8k code vocabulary")
        self.mapping = np.full(256, -1, dtype=np.int16)
        for letter in "ACDEFGHIKLMNPQRSTVWY":
            self.mapping[ord(letter)] = tokens[letter]
        if self.lengths.sum() != len(self.aa) or len(self.aa) != len(self.struct):
            raise ValueError("Input residue counts disagree")
        if (self.mapping[np.unique(self.aa)] < 0).any() or self.struct.min() < 0 or self.struct.max() >= 8192:
            raise ValueError("Input code out of range")
        self.reset()

    def reset(self, epoch=None):
        self.sizes = self.lengths
        self.starts = self.offsets
        if epoch is not None:
            frame = length_cropping(pd.DataFrame(dict(length=self.lengths)), epoch)
            self.sizes = frame["length"].to_numpy()
            # Upstream TokenizedProteinDataset chooses a half-open crop start.
            rng = np.random.RandomState(epoch + 1)
            self.starts = self.offsets + rng.randint(np.maximum(1, self.lengths - self.sizes))

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        return int(index)

    def collate(self, indices):
        lens = self.sizes[indices]
        matrix = np.full((2, len(indices), int(lens.max()) + 2), self.pad, dtype=np.int64)
        matrix[:, :, 0] = np.array(self.bos)[:, None]
        for i, (index, size) in enumerate(zip(indices, lens)):
            start = self.starts[index]
            view = slice(start, start + size)
            matrix[0, i, 1:size + 1] = self.struct[view] + self.shift
            matrix[1, i, 1:size + 1] = self.mapping[self.aa[view]]
            matrix[:, i, size + 1] = self.eos
        return {name: {"targets": torch.from_numpy(row)} for name, row in
                zip(("struct_tokens", "aatype_tokens"), matrix)}


class PairedData(pl.LightningDataModule):
    def __init__(self, folder, max_tokens):
        super().__init__()
        self.folder, self.max_tokens = folder, max_tokens

    def setup(self, stage):
        model = self.trainer.lightning_module.model
        self.train = PackedPairs(self.folder, "train", model)
        self.dev = PackedPairs(self.folder, "dev", model)
        if max(self.train.lengths.max(), self.dev.lengths.max()) > 512:
            raise ValueError("Expected at most 512 residues")

    def train_dataloader(self):
        epoch = self.trainer.current_epoch
        self.train.reset(epoch)
        sizes = self.train.sizes.tolist()
        sampler = SortishSampler(sizes, 1000, epoch=epoch)
        batches = ApproxBatchSampler(sampler, self.max_tokens, 800, sizes, max_len=512)
        return DataLoader(self.train, batch_sampler=batches, collate_fn=self.train.collate, pin_memory=True)

    def val_dataloader(self):
        # Exactly one evaluation per chain. All ranks run the same number of batches.
        world, rank = self.trainer.world_size, self.trainer.global_rank
        ordered = np.argsort(self.dev.lengths, kind="stable")
        count = int(np.ceil(len(ordered) / (world * max(1, self.max_tokens // self.dev.lengths.max()))))
        batches = [part[rank::world].tolist() for part in np.array_split(ordered, count)]
        if any(len(batch) < 4 for batch in batches):
            raise ValueError("Need at least four paired chains per validation minibatch")
        return DataLoader(self.dev, batch_sampler=batches, collate_fn=self.dev.collate, pin_memory=True)


class PairedTask(DPLM2TrainingTask):
    """Keep upstream masking, joint training step, validation and learning rate."""

    def configure_optimizers(self):
        opt = self.hparams.optimizer
        optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad), lr=opt.lr,
            weight_decay=opt.weight_decay, betas=tuple(opt.betas), fused=self.device.type == "cuda",
        )
        scheduler, options = get_scheduler(self.hparams.lr_scheduler, optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, **options}}

    def on_before_optimizer_step(self, optimizer):
        # Avoid logging a separate gradient norm for every weight on rank zero.
        pass

    def on_validation_start(self):
        devices = [self.device.index] if self.device.type == "cuda" else []
        self.validation_rng = torch.random.fork_rng(devices=devices)
        self.validation_rng.__enter__()
        torch.random.default_generator.manual_seed(1024 + self.global_rank)
        if devices:
            torch.cuda.manual_seed(1024 + self.global_rank)

    def on_validation_end(self):
        self.validation_rng.__exit__(None, None, None)
        self.validation_rng = None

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
        row = {k: float(metrics[k]) for k in keys if k in metrics}
        row.update(stage=stage, step=trainer.global_step, epoch=trainer.current_epoch + 1,
                   batches=trainer.num_training_batches, elapsed=round(time.monotonic() - self.start, 2))
        if torch.cuda.is_available():
            row["peak_bytes"] = torch.cuda.max_memory_allocated()
        print(json.dumps(row), flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step in (1, 10) or trainer.global_step % 100 == 0:
            self.report(trainer, "train")

    def on_validation_end(self, trainer, pl_module):
        self.report(trainer, "dev")


class Plateau(EarlyStopping):
    def on_validation_end(self, trainer, pl_module):
        if trainer.current_epoch + 1 >= 10:
            super().on_validation_end(trainer, pl_module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    pl.seed_everything(args.seed, workers=True)
    cfg = config(args.weights, args.steps)
    task = task_from_config(cfg)
    data = PairedData(args.data, cfg.datamodule.max_tokens)
    output = args.output
    if int(os.environ.get("RANK", 0)) == 0:
        output.mkdir(parents=True, exist_ok=bool(args.resume))
        OmegaConf.save(cfg, output / "settings.yaml")
        print("trainable", sum(p.numel() for p in task.parameters() if p.requires_grad), flush=True)
    best = ModelCheckpoint(dirpath=output, filename="best", monitor="val/loss", mode="min",
                           save_on_train_epoch_end=False, enable_version_counter=False,
                           save_weights_only=True)
    last = ModelCheckpoint(dirpath=output, filename="resume", save_on_train_epoch_end=True,
                           every_n_epochs=1, enable_version_counter=False, save_top_k=1)
    stop = Plateau("val/loss", min_delta=0.002, patience=16, check_on_train_epoch_end=False)
    trainer = pl.Trainer(
        accelerator="gpu", devices=int(os.environ["WORLD_SIZE"]), precision="bf16-mixed",
        strategy="ddp_find_unused_parameters_true", gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=args.steps, max_time=timedelta(hours=args.hours), max_epochs=cfg.trainer.max_epochs,
        reload_dataloaders_every_n_epochs=1, use_distributed_sampler=False,
        check_val_every_n_epoch=None, val_check_interval=cfg.trainer.val_check_interval,
        num_sanity_val_steps=0, enable_progress_bar=False, enable_model_summary=False,
        logger=CSVLogger(str(output), name="metrics", version="training", flush_logs_every_n_steps=1),
        callbacks=[Progress(), stop, best, last], log_every_n_steps=100,
    )
    trainer.fit(task, datamodule=data, ckpt_path=args.resume)
    if trainer.is_global_zero:
        result = dict(step=trainer.global_step, best=str(best.best_model_path),
                      score=float(best.best_model_score), plateau=bool(stop.stopped_epoch))
        (output / "finished.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)


if __name__ == "__main__":
    main()
