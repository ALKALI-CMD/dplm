"""Score unconditional backbone draws with the DPLM-2 self-consistency protocol.

Store scalar scores only. Keep the released metric and the full-length C-alpha
TM-align calculation separate because their coordinate layouts differ.
"""

import argparse
import importlib.util
import json
import random
import tempfile
import time
from pathlib import Path

import esm
import numpy as np
import pandas as pd
import tmtools
import torch

from byprot.utils.protein import utils as evaluation
from pair_structure_tokens import digest


def load_inverse(directory, device):
    """Use the vanilla 48-neighbor full-backbone evaluator."""
    path = directory / "protein_mpnn_utils.py"
    spec = importlib.util.spec_from_file_location("mpnn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = torch.load(directory / "vanilla_model_weights/v_48_020.pt",
                       map_location="cpu", weights_only=True)
    model = module.ProteinMPNN(21, 128, 128, 128, k_neighbors=state["num_edges"], augment_eps=0.)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return module, model.eval().requires_grad_(False).to(device)


def write_reference(path, backbone):
    """Use the same PDB rounding and atom ordering as the upstream evaluator."""
    if backbone.shape[1:] != (4, 3) or not torch.isfinite(backbone).all():
        raise ValueError("Expected N, CA, C and O")
    x = np.zeros((len(backbone), 37, 3), dtype=np.float32)
    x[:, [0, 1, 2, 4]] = backbone.numpy()
    mask = np.zeros(x.shape[:2], dtype=bool)
    mask[:, [0, 1, 2, 4]] = True
    evaluation.write_prot_to_pdb(x, str(path), overwrite=True, no_indexing=True, atom37_mask=mask)


@torch.inference_mode()
def evaluator_input(path, inverse):
    """Mirror the single draw in the reference evaluation, including RNG order."""
    module, net = inverse
    device = next(net.parameters()).device
    random.seed(38)
    np.random.seed(38)
    torch.manual_seed(38)
    batch = module.parse_PDB(str(path))
    parts = module.tied_featurize(batch, device, None)
    x, initial, mask, _, chain, encoding = parts[:6]
    positions, omitted, residue = parts[10:13]
    if len(mask) != 1 or not (mask * chain * positions).bool().all():
        raise ValueError("Expected one complete chain")
    omit = np.zeros(21, dtype=np.float32)
    omit[-1] = 1
    # The reference CLI draws once to score the input before sampling.
    torch.randn(chain.shape, device=device)
    output = net.sample(
        x, torch.randn(chain.shape, device=device), initial, chain, encoding, residue,
        mask=mask, temperature=0.1, omit_AAs_np=omit, bias_AAs_np=np.zeros_like(omit),
        chain_M_pos=positions, omit_AA_mask=omitted, bias_by_res=parts[18],
    )["S"]
    if output.shape != mask.shape or output.max() >= 20 or output.min() < 0:
        raise ValueError("Invalid evaluator intermediate")
    return "".join("ACDEFGHIKLMNPQRSTVWY"[i] for i in output[0].tolist())


def measure(reference, folded):
    """Run the released score verbatim and compare with full C-alpha traces."""
    row = pd.DataFrame([dict(folded_path=str(folded), header="pred", plddt=None)])
    native = evaluation.process_folded_outputs(str(reference), row).iloc[0]
    ca = [evaluation.du.parse_pdb_feats("sample", str(path))["bb_positions"]
          for path in (reference, folded)]
    if ca[0].shape != ca[1].shape or ca[0].shape[1:] != (3,):
        raise ValueError("Unequal C-alpha traces")
    seq = "A" * len(ca[0])
    _, full = evaluation.calc_tm_score(*ca, seq, seq)
    return dict(bb_rmsd=float(native.bb_rmsd), bb_tmscore=float(native.bb_tmscore),
                ca_rmsd=float(native.ca_rmsd), ca_tmalign=float(full))


@torch.no_grad()
def assess(bb, inverse, fold):
    with tempfile.TemporaryDirectory() as tmp:
        ref, pred = Path(tmp) / "sample.pdb", Path(tmp) / "folded.pdb"
        write_reference(ref, bb)
        text = evaluator_input(ref, inverse)
        if len(text) != len(bb):
            raise ValueError("Chain length changed during evaluation")
        prediction = fold.infer(text)
        pred.write_text(fold.output_to_pdb(prediction)[0])
        return measure(ref, pred)


def draws(folder):
    """Yield the complete ordered set of attempts, including any failed draws."""
    cfg = json.loads((folder / "settings.json").read_text())
    for length in cfg["lengths"]:
        offset = 0
        for path in sorted(folder.glob(f"batch_{length:04d}_*.pt")):
            batch = torch.load(path, map_location="cpu", weights_only=True)
            if batch["backbone"].shape != (len(batch["valid"]), length, 4, 3):
                raise ValueError("Incomplete sample batch")
            for ok, bb in zip(batch["valid"], batch["backbone"]):
                yield f"D{length:03d}R{offset:04d}", length, bb if ok else None
                offset += 1
        if offset != cfg["samples"]:
            raise ValueError("Sample count differs from the original budget")


def score(folder, mpnn, output):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(folder.glob("batch_*.pt")) + [folder / "settings.json", Path(__file__),
            Path(evaluation.__file__), mpnn / "protein_mpnn_utils.py",
            mpnn / "vanilla_model_weights/v_48_020.pt"]
    spec = dict(files={path.name: digest(path) for path in files}, tmtools=tmtools.__version__,
                seed=38, attempts=json.loads((folder / "finished.json").read_text())["attempts"])
    settings = output / "source.json"
    if settings.exists() and json.loads(settings.read_text()) != spec:
        raise ValueError("Inputs or software changed during evaluation")
    settings.write_text(json.dumps(spec, indent=2) + "\n")
    inverse = load_inverse(mpnn, "cuda")
    fold = esm.pretrained.esmfold_v1().eval().requires_grad_(False).to("cuda")
    rows = []
    for index, (key, length, bb) in enumerate(draws(folder), 1):
        dest = output / f"{key}.json"
        if not dest.exists():
            row = dict(query=key, length=length, complete=bb is not None)
            if bb is not None:
                row.update(assess(bb, inverse, fold))
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(dest)
        rows.append(json.loads(dest.read_text()))
        if index == 1 or index % 10 == 0:
            print(index, spec["attempts"], "elapsed", round(time.monotonic() - started, 2), flush=True)
    if len(rows) != spec["attempts"]:
        raise ValueError("Did not visit every attempt")
    pd.DataFrame(rows).to_csv(output / "scores.csv", index=False)
    (output / "finished.json").write_text(json.dumps(dict(seconds=time.monotonic() - started,
        count=len(rows), sha256=digest(output / "scores.csv"),
        peak_bytes=torch.cuda.max_memory_allocated()), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draws", type=Path)
    parser.add_argument("mpnn", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.draws, args.mpnn, args.output)
