"""Follow-up to Stage 2: nested training sets and pitch-controlled evaluation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import median

import soundfile as sf
import torch
from torch.nn import functional as F
import torchaudio

from music_embeddings.retrieval import evaluate, rank_neighbors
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


def subset_cache(source, target, split, from_split=None):
    """Copy cached rows by note ID, including for unchanged dev/test splits."""
    old_path, new_path = source / "splits.json", target / "splits.json"
    from_split = from_split or split
    old = json.loads(old_path.read_text())["records"][from_split]
    new = json.loads(new_path.read_text())["records"][split]
    indices = {row["note"]: i for i, row in enumerate(old)}
    selected = [indices[row["note"]] for row in new]
    if any(old[i] != row for i, row in zip(selected, new, strict=True)):
        raise ValueError(f"Cached metadata does not match target {split}")
    cache = torch.load(source / f"{from_split}.pt", map_location="cpu", weights_only=True, mmap=True)
    if cache["manifest_sha256"] != sha(old_path) or len(cache["x"]) != len(old):
        raise ValueError(f"Cached {split} does not match source manifest")
    x = cache["x"] if old == new else cache["x"][selected]
    temporary = target / f"{split}.tmp"
    torch.save({"x": x, "manifest_sha256": sha(new_path)}, temporary)
    temporary.replace(target / f"{split}.pt")
    print(f"{target.name}/{split}: reused {len(new)} cached features", flush=True)


def fold_manifest(original, output, fold):
    manifest = json.loads(original.read_text())
    instruments = sorted(manifest["instruments"]["train"])
    random.Random(2026).shuffle(instruments)
    heldout = set(instruments[80 * fold:80 * (fold + 1)])
    by_id = defaultdict(list)
    rest = []
    for row in manifest["records"]["train"]:
        if row["instrument"] in heldout:
            by_id[row["instrument"]].append(row)
        else:
            rest.append(row)
    sample = [row for key in sorted(by_id) for row in sorted(
        random.Random(f"2026/{key}").sample(by_id[key], 20), key=lambda r: r["note"])]
    manifest["instruments"]["train"] = sorted(set(instruments) - heldout)
    manifest["instruments"]["test"] = sorted(heldout)
    manifest["records"]["train"] = rest
    manifest["records"]["test"] = sample
    manifest["clips"] = {k: len(v) for k, v in manifest["records"].items()}
    manifest["source"] = "official NSynth train only"
    manifest["fold"] = {"index": fold, "instrument_seed": 2026, "queries_per_instrument": 20}
    write_json(output, manifest)
    print(manifest["fold"], manifest["clips"], flush=True)


def query_statistics(order, labels, pitches=None, min_gap=1):
    """Return per-query precision, recall, and AP (NaN for zero positives)."""
    labels = torch.as_tensor(labels)
    eligible = torch.ones_like(order, dtype=torch.bool)
    if pitches is not None:
        pitches = torch.as_tensor(pitches)
        eligible = (pitches[order] - pitches[:, None]).abs().ge(min_gap)
    relevant = (labels[order].eq(labels[:, None]) & eligible).float()
    rank = eligible.cumsum(1)
    hits = relevant.cumsum(1)
    positives = hits[:, -1]
    no_match = positives.eq(0)
    ap = ((hits.div(rank.clamp_min(1)) * relevant).sum(1) / positives).masked_fill(no_match, torch.nan)
    metrics = {"mAP": ap}
    for k in (1, 5, 10):
        top = (relevant * rank.le(k)).sum(1)
        metrics[f"P@{k}"] = (top / rank[:, -1].clamp(1, k)).masked_fill(no_match, torch.nan)
    metrics["R@10"] = ((relevant * rank.le(10)).sum(1) / positives).masked_fill(no_match, torch.nan)
    return metrics


def filtered_metrics(order, labels, pitches):
    """Calculate query-mean metrics on galleries restricted to different pitches."""
    statistics = query_statistics(order, labels, pitches)
    count = int(torch.isfinite(statistics["mAP"]).sum())
    if not count:
        raise ValueError("No query has a different-pitch positive")
    return {"queries": count, **{key: value.nanmean().item() for key, value in statistics.items()}}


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


def octave_diagnostic(manifest, embedding_path, output):
    rows = json.loads(manifest.read_text())["records"]["test"]
    labels = {name: i for i, name in enumerate(sorted({r["instrument"] for r in rows}))}
    y = torch.tensor([labels[r["instrument"]] for r in rows])
    pitches = torch.tensor([r["pitch"] for r in rows])
    embeddings = torch.load(embedding_path, map_location="cpu", weights_only=True)
    results = {}
    for name, emb in embeddings.items():
        stats = query_statistics(rank_neighbors(emb), y, pitches, min_gap=12)
        eligible = torch.isfinite(stats["mAP"])
        results[name] = {"queries": int(eligible.sum()), "excluded_queries": int((~eligible).sum()),
                         **{k: v[eligible].mean().item() for k, v in stats.items()}}
    write_json(output, results)
    print(results, flush=True)


def prototype_diagnostic(manifest, embedding_path, output):
    """Rank one fixed, representative reference note per instrument."""
    rows = json.loads(manifest.read_text())["records"]["test"]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        velocity = int(row["note"].rsplit("-", 1)[1])
        groups[row["instrument"]].append((i, row["pitch"], velocity))
    refs = []
    for members in groups.values():
        center_pitch = median([pitch for _, pitch, _ in members])
        center_velocity = median([velocity for _, _, velocity in members])
        exemplar = min(members, key=lambda r: (abs(r[1] - center_pitch), abs(r[2] - center_velocity), rows[r[0]]["note"]))
        refs.append(exemplar[0])
    refs_set = set(refs)
    queries = [i for i in range(len(rows)) if i not in refs_set]
    correct = {rows[i]["instrument"]: col for col, i in enumerate(refs)}
    expected = torch.tensor([correct[rows[i]["instrument"]] for i in queries])
    cross_pitch = torch.tensor([rows[i]["pitch"] != rows[refs[c]]["pitch"]
                                for i, c in zip(queries, expected.tolist(), strict=True)])
    results = {}
    embeddings = torch.load(embedding_path, map_location="cpu", weights_only=True)
    for method, emb in embeddings.items():
        if len(emb) != len(rows) or not torch.isfinite(emb).all():
            raise ValueError(f"Invalid embedding set for {method}")
        order = (emb[queries].float() @ emb[refs].float().T).argsort(dim=1, descending=True, stable=True)
        ranks = order.eq(expected[:, None]).nonzero()[:, 1] + 1
        results[method] = {
            name: {"queries": len(r), "MRR": r.float().reciprocal().mean().item(),
                   "top1": r.eq(1).float().mean().item(), "top5_hit": r.le(5).float().mean().item()}
            for name, r in (("all", ranks), ("different_pitch_from_target", ranks[cross_pitch])) if len(r)
        }
    write_json(output, {"references": [rows[i] for i in refs], "metrics": results})
    print(results, flush=True)


def time_pooled_mfcc(rows, data):
    """Fixed temporal bins retain which part of the clip produced a feature."""
    transform = torchaudio.transforms.MFCC(sample_rate=16000, n_mfcc=20,
                                           melkwargs={"n_fft": 1024, "hop_length": 256, "n_mels": 80})
    vectors = []
    for row in rows:
        audio, rate = sf.read(data / "audio" / (row["note"] + ".wav"), dtype="float32", always_2d=True)
        if rate != 16000:
            raise ValueError(f"Unexpected sample rate: {rate}")
        mfcc = transform(torch.from_numpy(audio).T).squeeze(0)
        vectors.append(torch.cat([v for part in mfcc.tensor_split(4, dim=1)
                                  for v in (part.mean(1), part.std(1))]))
    return F.normalize(torch.stack(vectors), dim=1)


def mfcc_diagnostic(manifest, data, output):
    rows = json.loads(manifest.read_text())["records"]["test"]
    labels = {name: i for i, name in enumerate(sorted({r["instrument"] for r in rows}))}
    y = torch.tensor([labels[r["instrument"]] for r in rows])
    pitches = torch.tensor([r["pitch"] for r in rows])
    emb = time_pooled_mfcc(rows, data)
    result = {"unrestricted": evaluate(emb, y), "different_pitch": filtered_metrics(rank_neighbors(emb), y, pitches)}
    write_json(output, result)
    print(result, flush=True)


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
    cache.add_argument("--from-split", choices=("train", "dev", "test"))
    fold = sub.add_parser("fold")
    fold.add_argument("--original", type=Path, required=True)
    fold.add_argument("--out", type=Path, required=True)
    fold.add_argument("--index", type=int, choices=range(4), required=True)
    for name in ("pitch", "prototypes", "octave"):
        diagnostic = sub.add_parser(name)
        diagnostic.add_argument("--manifest", type=Path, required=True)
        diagnostic.add_argument("--embeddings", type=Path, required=True)
        diagnostic.add_argument("--out", type=Path, required=True)
    temporal = sub.add_parser("time-mfcc")
    temporal.add_argument("--manifest", type=Path, required=True)
    temporal.add_argument("--data", type=Path, required=True)
    temporal.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "nested":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        nested_manifest(args.original, args.data, args.out, args.cap)
    elif args.command == "cache":
        subset_cache(args.source, args.target, args.split, args.from_split)
    elif args.command == "fold":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fold_manifest(args.original, args.out, args.index)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.command == "time-mfcc":
            mfcc_diagnostic(args.manifest, args.data, args.out)
        else:
            score = {"pitch": pitch_diagnostic, "prototypes": prototype_diagnostic,
                     "octave": octave_diagnostic}[args.command]
            score(args.manifest, args.embeddings, args.out)


if __name__ == "__main__":
    main()
