"""Pair a Foldseek sequence database with cached per-residue structure IDs.

Each input .pt file contains names, lengths and a flat ids tensor. Outputs store
packed residue codes on disk, with no BOS, EOS, padding or vocabulary offsets.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def database(path):
    names = {}
    with Path(f"{path}.lookup").open() as stream:
        for line in stream:
            key, name, *_ = line.strip().split("\t")
            if name in names:
                raise ValueError("Ambiguous sequence name")
            names[name] = int(key)
    index = np.loadtxt(f"{path}.index", dtype=np.int64)
    if not np.array_equal(index[:, 0], np.arange(len(index))) or len(names) != len(index):
        raise ValueError("Expected one lookup entry for every ordered database row")
    return path.read_bytes(), names, index


def pair(db, source, dest, seen, codes=8192):
    raw, names, index = db
    item = torch.load(source, map_location="cpu", weights_only=True)
    ids, lengths = item["ids"], torch.as_tensor(item["lengths"], dtype=torch.long)
    if lengths.ndim != 1 or len(item["names"]) != len(lengths) or lengths.min() < 1:
        raise ValueError("Incorrect number of chains")
    if ids.ndim != 1 or len(ids) != int(lengths.sum()) or ids.min() < 0 or ids.max() >= codes:
        raise ValueError("Wrong number of residues or invalid structure IDs")
    if ids.is_floating_point():
        raise ValueError("Expected integer structure IDs")
    sequences = bytearray()
    for name, n in zip(item["names"], lengths.tolist()):
        key = names[name]
        if key in seen:
            raise ValueError("Repeated chain within a split or across splits")
        seen.add(key)
        _, start, size = index[key]
        record = raw[start:start + size]
        if not record.endswith(b"\n\0") or len(record) != n + 2:
            raise ValueError("Sequence and structure lengths disagree")
        sequences.extend(record[:-2])
    if set(sequences) - set(b"ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Nonstandard residue")
    torch.save(dict(aa=torch.frombuffer(sequences, dtype=torch.uint8),
                    ids=ids.short(), lengths=lengths.int()), dest)
    return dict(count=len(lengths), residues=len(ids), max_length=int(lengths.max()),
                source_sha256=digest(source), sha256=digest(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("dev", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--codes", type=int, default=8192, choices=(4096, 8192))
    parser.add_argument("--base-vocab", type=Path, help="Released DPLM-2 vocab.txt for a smaller codebook")
    args = parser.parse_args()
    if args.codes != 8192 and not args.base_vocab:
        parser.error("A smaller codebook requires --base-vocab")
    args.output.mkdir(parents=True, exist_ok=False)
    db = database(args.database)
    report = {"database": {ext: digest(Path(f"{args.database}{ext}"))
                           for ext in ("", ".lookup", ".index")}}
    report["codes"] = args.codes
    if args.codes != 8192:
        # Keep all 33 sequence tokens, three structure control tokens and the final mask.
        original = args.base_vocab.read_text().splitlines()
        if original[36:-1] != [f"{i:04d}" for i in range(8192)] or original[-1] != "<mask_struct>":
            raise ValueError("Expected the released 8192-code DPLM-2 vocabulary")
        vocab = args.output / "vocab.txt"
        vocab.write_text("\n".join(original[:36 + args.codes] + original[-1:]) + "\n")
        report["vocab_sha256"] = digest(vocab)
    seen = set()
    for split in ("train", "dev"):
        report[split] = pair(db, getattr(args, split), args.output / f"{split}.pt", seen, args.codes)
        print(split, report[split], flush=True)
    report["unused"] = len(db[1]) - len(seen)
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
