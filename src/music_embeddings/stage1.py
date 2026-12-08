"""Prepare an instrument-disjoint NSynth split and cache log-Mel features."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from music_embeddings.audio_corpus import load_mel

SEED = 1337


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def make_splits(data, run):
    examples = json.loads((data / "examples.json").read_text())
    by_instrument = defaultdict(list)
    for note, meta in sorted(examples.items()):
        by_instrument[meta["instrument_str"]].append({
            "note": note, "instrument": meta["instrument_str"],
            "family": meta["instrument_family_str"], "pitch": meta["pitch"],
        })
        if not (data / "audio" / f"{note}.wav").is_file():
            raise FileNotFoundError(note)
    names = sorted(by_instrument)
    fit, held = names[::2], names[1::2]
    dev = set(random.Random(SEED).sample(fit, 5))
    instruments = {"train": sorted(set(fit) - dev), "dev": sorted(dev), "test": held}
    if [len(ids) for ids in instruments.values()] != [22, 5, 26]:
        raise ValueError("Expected the original NSynth test archive with 53 instruments")
    groups = list(map(set, instruments.values()))
    assert all(not (a & b) for i, a in enumerate(groups) for b in groups[i + 1:])
    splits = {name: [row for inst in ids for row in by_instrument[inst]]
              for name, ids in instruments.items()}
    assert len(splits["test"]) == 1921
    manifest = {"source": "nsynth-test", "seed": SEED, "cap": None, "filter": None,
                "instruments": instruments, "records": splits,
                "clips": {s: len(rows) for s, rows in splits.items()}}
    write_json(run / "splits.json", manifest)
    print(manifest["clips"], flush=True)


def precompute(data, run, splits):
    manifest = json.loads((run / "splits.json").read_text())
    digest = sha(run / "splits.json")
    for split in splits:
        t0 = time.monotonic()
        records = manifest["records"][split]
        features = torch.empty((len(records), 80, 251), dtype=torch.float16)
        for idx, record in enumerate(records):
            item = load_mel(data / "audio" / (record["note"] + ".wav"))
            if item.shape != (80, 251) or not torch.isfinite(item).all():
                raise ValueError(f"Bad log-Mel for {record['note']}: {item.shape}")
            features[idx] = item
        temp = run / f"{split}.tmp"
        torch.save({"x": features, "manifest_sha256": digest}, temp)
        temp.replace(run / f"{split}.pt")
        print(f"{split}: {len(records)} features in {time.monotonic() - t0:.1f}s", flush=True)


def read_split(run, split, device):
    path = run / "splits.json"
    manifest = json.loads(path.read_text())
    rows = manifest["records"][split]
    cache = torch.load(run / f"{split}.pt", map_location="cpu", weights_only=True)
    if cache["manifest_sha256"] != sha(path) or len(cache["x"]) != len(rows):
        raise ValueError(f"Stale cache for {split}")
    labels = {key: i for i, key in enumerate(manifest["instruments"][split])}
    return cache["x"].to(device), torch.tensor([labels[r["instrument"]] for r in rows], device=device), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("split")
    prep = sub.add_parser("prepare")
    prep.add_argument("splits", nargs="+", choices=("train", "dev", "test"))
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.command == "split":
        make_splits(args.data, args.run)
    else:
        precompute(args.data, args.run, args.splits)


if __name__ == "__main__":
    main()
