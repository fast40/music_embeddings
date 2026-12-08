"""Follow-up to Stage 2: nested training sets and pitch-controlled evaluation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch

from music_embeddings.retrieval import rank_neighbors
from music_embeddings.stage1 import SEED, sha, write_json


def nested_manifest(original, data, output, cap):
    manifest = json.loads(original.read_text())
    base = defaultdict(list)
    for row in manifest["records"]["train"]:
        base[row["instrument"]].append(row)
    all_rows = defaultdict(list)
    for note, meta in sorted(json.loads((data / "examples.json").read_text()).items()):
        name = meta["instrument_str"]
        if name in base:
            all_rows[name].append({"note": note, "instrument": name,
                                   "family": meta["instrument_family_str"], "pitch": meta["pitch"]})
    train = []
    for instrument in manifest["instruments"]["train"]:
        retained = {row["note"] for row in base[instrument]}
        rows = all_rows[instrument]
        if not retained <= {r["note"] for r in rows}:
            raise ValueError(f"Official train is missing original notes from {instrument}")
        extra = [row for row in rows if row["note"] not in retained]
        random.Random(f"{SEED}/{instrument}").shuffle(extra)
        if cap is not None:
            if cap < len(retained):
                raise ValueError("New cap must include all original notes")
            extra = extra[:cap - len(retained)]
        train.extend(sorted(base[instrument] + extra, key=lambda r: r["note"]))
    manifest["cap"]["train"] = cap
    manifest["records"]["train"] = train
    manifest["clips"]["train"] = len(train)
    manifest["extension"] = "Original 24-cap train notes plus a seeded per-instrument prefix of remaining notes"
    write_json(output, manifest)
    print({"cap": cap, "counts": manifest["clips"]}, flush=True)


def subset_cache(source, target, split):
    """Copy cached rows by note ID, including for unchanged dev/test splits."""
    old_path, new_path = source / "splits.json", target / "splits.json"
    old = json.loads(old_path.read_text())["records"][split]
    new = json.loads(new_path.read_text())["records"][split]
    indices = {row["note"]: i for i, row in enumerate(old)}
    selected = [indices[row["note"]] for row in new]
    if any(old[i] != row for i, row in zip(selected, new, strict=True)):
        raise ValueError(f"Cached metadata does not match target {split}")
    cache = torch.load(source / f"{split}.pt", map_location="cpu", weights_only=True, mmap=True)
    if cache["manifest_sha256"] != sha(old_path) or len(cache["x"]) != len(old):
        raise ValueError(f"Cached {split} does not match source manifest")
    x = cache["x"] if old == new else cache["x"][selected]
    temporary = target / f"{split}.tmp"
    torch.save({"x": x, "manifest_sha256": sha(new_path)}, temporary)
    temporary.replace(target / f"{split}.pt")
    print(f"{target.name}/{split}: reused {len(new)} cached features", flush=True)


def filtered_metrics(order, labels, pitches):
    """Different-pitch gallery; return query means and the eligible row mask."""
    labels = torch.as_tensor(labels)
    pitches = torch.as_tensor(pitches)
    eligible = pitches[order].ne(pitches[:, None])
    relevant = (labels[order].eq(labels[:, None]) & eligible).float()
    rank = eligible.cumsum(1)
    hits = relevant.cumsum(1)
    positives = hits[:, -1]
    valid = positives.gt(0)
    if not valid.any():
        raise ValueError("No query has a different-pitch positive")
    ap = (hits.div(rank.clamp_min(1)) * relevant).sum(1)[valid] / positives[valid]
    metrics = {"queries": int(valid.sum()), "mAP": ap.mean().item()}
    for k in (1, 5, 10):
        top = (relevant * rank.le(k)).sum(1)[valid]
        metrics[f"P@{k}"] = (top / rank[:, -1][valid].clamp(1, k)).mean().item()
    metrics["R@10"] = ((relevant * rank.le(10)).sum(1)[valid] / positives[valid]).mean().item()
    return metrics


def pitch_diagnostic(manifest, embedding_path, output):
    rows = json.loads(manifest.read_text())["records"]["test"]
    fit = {name: i for i, name in enumerate(sorted({r["instrument"] for r in rows}))}
    labels = torch.tensor([fit[r["instrument"]] for r in rows])
    pitches = torch.tensor([r["pitch"] for r in rows])
    embeddings = torch.load(embedding_path, map_location="cpu", weights_only=True)
    results = {}
    for method, emb in embeddings.items():
        if len(emb) != len(rows):
            raise ValueError(f"Embedding order does not match manifest for {method}")
        order = rank_neighbors(emb)
        first = order[:, 0]
        same_pitch = pitches[first].eq(pitches)
        correct = labels[first].eq(labels)
        strata = Counter(("correct" if hit else "error", "same_pitch" if same else "different_pitch")
                         for hit, same in zip(correct.tolist(), same_pitch.tolist(), strict=True))
        results[method] = {"different_pitch": filtered_metrics(order, labels, pitches),
                           "original_top1": {result: {pitch: strata[result, pitch]
                                                      for pitch in ("same_pitch", "different_pitch")}
                                             for result in ("correct", "error")}}
    write_json(output, results)
    print(results, flush=True)


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    nested = sub.add_parser("nested")
    nested.add_argument("--original", type=Path, required=True)
    nested.add_argument("--data", type=Path, required=True)
    nested.add_argument("--out", type=Path, required=True)
    nested.add_argument("--cap", type=int, help="Note cap per training instrument; omit for all notes")
    cache = sub.add_parser("cache")
    cache.add_argument("--source", type=Path, required=True)
    cache.add_argument("--target", type=Path, required=True)
    cache.add_argument("split", choices=("train", "dev", "test"))
    pitch = sub.add_parser("pitch")
    pitch.add_argument("--manifest", type=Path, required=True)
    pitch.add_argument("--embeddings", type=Path, required=True)
    pitch.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "nested":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        nested_manifest(args.original, args.data, args.out, args.cap)
    elif args.command == "cache":
        subset_cache(args.source, args.target, args.split)
    elif args.command == "pitch":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pitch_diagnostic(args.manifest, args.embeddings, args.out)


if __name__ == "__main__":
    main()
