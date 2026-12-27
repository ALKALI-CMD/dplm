"""Export fixed-length backbone benchmark draws using the released DPLM-2 sampler."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from byprot.models.dplm2 import MultimodalDiffusionProteinLanguageModel
from generate_dplm2 import initialize_generation


def load_local(weights, device):
    """Load the local Hugging Face network and structure tokenizer in inference mode."""
    lm = str(weights / "dplm2_650m")
    config = {
        "tokenizer": {"vocab_file": lm},
        "struct_tokenizer": {"exp_path": str(weights / "struct_tokenizer")},
    }
    model = MultimodalDiffusionProteinLanguageModel.from_pretrained(lm, cfg_override=config)
    with torch.serialization.safe_globals([argparse.Namespace]):
        tokenizer = model.struct_tokenizer
    assert tokenizer is not None
    return model.eval().requires_grad_(False).to(device)


def structure_ids(model, tokens):
    """Map joint vocabulary indices to zero-based LFQ IDs and flag all incomplete attempts."""
    code_zero = model.tokenizer._token_to_id["0000"]
    codes = tokens[:, 1:-1] - code_zero
    valid = (tokens[:, 0] == model.struct_bos_id) & (tokens[:, -1] == model.struct_eos_id)
    valid &= ((codes >= 0) & (codes < 8192)).all(dim=1)
    return codes, valid


@torch.no_grad()
def export(model, folder, lengths, samples, batch_size, steps, seed):
    """Keep one ordered row per attempt, its sampled IDs, and its decoded N, CA, C and O atoms."""
    folder.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = next(model.net.parameters()).device
    expected = [f"{i:04d}" for i in range(8192)]
    if model.tokenizer.all_tokens[36:8228] != expected:
        raise ValueError("Unexpected structure vocabulary layout")
    settings = dict(lengths=lengths, samples=samples, batch_size=batch_size, steps=steps,
                    seed=seed, sampling_strategy="annealing@2.0:0.1",
                    unmasking_strategy="stochastic1.0", temperature=1.0)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    started = time.monotonic()
    for length in lengths:
        init = initialize_generation(
            task="backbone_generation", num_seqs=samples, length=length,
            tokenizer=model.tokenizer, device=device, batch_size=batch_size
        )
        count = 0
        for i, prompts in enumerate(init):
            batch = prompts.chunk(2, dim=1)[0]
            if batch.shape[1] != length + 2:
                raise ValueError("Wrong number of structure positions")
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                result = model.generate(
                    input_tokens=batch, max_iter=steps, temperature=settings["temperature"],
                    sampling_strategy=settings["sampling_strategy"],
                    unmasking_strategy=settings["unmasking_strategy"]
                )
            tokens = result["output_tokens"].cpu()
            if tokens.shape != batch.shape:
                raise ValueError("Sampling changed the batch shape")
            ids, valid = structure_ids(model, tokens)
            coords = torch.full((len(ids), length, 4, 3), torch.nan)
            for j in valid.nonzero().flatten().tolist():
                decoded = model.struct_tokenizer.detokenize(ids[j:j+1].to(device))
                atoms = [0, 1, 2, 4]
                bb = decoded["atom37_positions"][0, :, atoms].float().cpu()
                if torch.isfinite(bb).all() and decoded["atom37_mask"][0, :, atoms].bool().all():
                    coords[j] = bb
                else:
                    valid[j] = False
            name = folder / f"batch_{length:04d}_{i:04d}.pt"
            torch.save(dict(output_tokens=tokens, ids=ids, valid=valid, backbone=coords), name)
            count += len(ids)
            print(name.name, "valid", int(valid.sum()), "of", len(ids), "seconds",
                  round(time.monotonic() - started, 2), flush=True)
        if count != samples:
            raise ValueError("Incomplete attempt count")
    report = dict(seconds=time.monotonic() - started, attempts=len(lengths) * samples,
                  peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0)
    (folder / "finished.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[100, 200, 300, 400, 500])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=111)
    args = parser.parse_args()
    export(load_local(args.weights, "cuda"), args.output, args.lengths, args.samples,
           args.batch_size, args.steps, args.seed)
