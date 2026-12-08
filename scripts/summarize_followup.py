"""Generate traceable summaries for the follow-up tables from verified artifacts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from music_embeddings.followup import query_statistics
from music_embeddings.retrieval import rank_neighbors
from music_embeddings.stage1 import balanced_batches, sha, write_json


VARIANTS = {
    "cap24": "24 clips/ID",
    "cap96": "96 clips/ID",
    "full": "All available",
    "full-long": "All available, longer",
    "full-classifier": "Cross-entropy, longer",
    "full-pitch": "Pitch-diverse SupCon, longer",
    "classifier": "Cross-entropy",
    "pitch-diverse": "Pitch-diverse SupCon",
}


def read(path):
    return json.loads(path.read_text())


def summarize(run):
    split = read(run / "splits.json")
    selection = read(run / "selection.json")
    chosen = selection["chosen"]
    config = chosen["config"]
    if config["manifest_sha256"] != sha(run / "splits.json"):
        raise ValueError(f"Stale selection for {run}")
    labels = {name: i for i, name in enumerate(split["instruments"]["train"])}
    rows = split["records"]["train"]
    y = torch.tensor([labels[r["instrument"]] for r in rows])
    pitches = [r["pitch"] for r in rows] if config.get("pitch_diverse") else None
    seen = set()
    for epoch in range(1, chosen["best"]["epoch"] + 1):
        batches = balanced_batches(y, config["seed"] + epoch, config["steps_per_epoch"], pitches=pitches)
        seen.update(idx for batch in batches for idx in batch)
    return {"train_clips": split["clips"]["train"], "distinct_notes_drawn": len(seen),
            "maximum_updates": config["steps_per_epoch"] * config["epochs"],
            "selected_updates": config["steps_per_epoch"] * chosen["best"]["epoch"],
            "selection": chosen["weights"], "dev_mAP": chosen["best"]["mAP"],
            "test": read(run / "metrics.json")["cnn"],
            "different_pitch": read(run / "pitch.json")["cnn"]["different_pitch"],
            "manifest_sha256": config["manifest_sha256"], "checkpoint_sha256": chosen["weights_sha256"]}


def paired_bootstrap(groups, left, right, replicates=4000, seed=1337):
    """Resample query instruments; the retrieved gallery stays fixed."""
    table = defaultdict(list)
    for i, label in enumerate(groups):
        table[label].append(i)
    delta = left - right
    stats = [delta[idx].sum().item() for idx in table.values()]
    counts = [len(idx) for idx in table.values()]
    rng = torch.Generator().manual_seed(seed)
    picked = torch.randint(len(counts), (replicates, len(counts)), generator=rng)
    scores = torch.tensor(stats)[picked].sum(1) / torch.tensor(counts)[picked].sum(1)
    bounds = torch.quantile(scores, torch.tensor([0.025, 0.975])).tolist()
    return {"observed": delta.mean().item(), "percentile_95": bounds,
            "clusters": len(counts), "replicates": replicates, "seed": seed}


def verify_bootstrap(original, comparisons):
    manifest = read(original / "splits.json")
    rows = manifest["records"]["test"]
    labels = {name: i for i, name in enumerate(manifest["instruments"]["test"])}
    group = [labels[r["instrument"]] for r in rows]
    pitch = [r["pitch"] for r in rows]
    saved = read(original / "metrics.json")
    embs = torch.load(original / "test_embeddings.pt", map_location="cpu", weights_only=True)
    plain, filtered = {}, {}
    for method in ("cnn", "mfcc"):
        ranking = rank_neighbors(embs[method])
        plain[method] = query_statistics(ranking, group)["mAP"]
        if abs(plain[method].mean().item() - saved[method]["mAP"]) > 1e-6:
            raise ValueError(f"Failed to reconcile {method} with original mAP")
        filtered[method] = query_statistics(ranking, group, pitch)["mAP"]
    result = {
        "original_cnn_minus_mfcc": paired_bootstrap(group, plain["cnn"], plain["mfcc"]),
        "different_pitch_cnn_minus_mfcc": paired_bootstrap(group, filtered["cnn"], filtered["mfcc"]),
    }
    for name, (left, right) in comparisons.items():
        pairs = []
        for run in (left, right):
            if read(run / "splits.json")["records"]["test"] != rows:
                raise ValueError(f"Unmatched held-out records for {run}")
            emb = torch.load(run / "test_embeddings.pt", map_location="cpu", weights_only=True)["cnn"]
            statistic = query_statistics(rank_neighbors(emb), group)["mAP"]
            if abs(statistic.mean().item() - read(run / "metrics.json")["cnn"]["mAP"]) > 1e-6:
                raise ValueError(f"Failed to reconcile {run} with its saved mAP")
            pairs.append(statistic)
        result[name] = paired_bootstrap(group, *pairs)
    return result


def write_tables(out, result):
    row_end = r" \\" + "\n"
    (out / "scaling.tex").write_text("".join(
        f"{VARIANTS[key]} & {r['train_clips']:,} & {r['dev_mAP']:.3f} & {r['test']['mAP']:.3f}" + row_end
        for key, r in result.items() if key in ("cap24", "cap96", "full", "full-long")
    ))
    (out / "methods.tex").write_text("".join(
        f"{label} & {r['dev_mAP']:.3f} & {r['test']['mAP']:.3f} & {r['different_pitch']['mAP']:.3f}" + row_end
        for key, label in (("cap96", "SupCon"), ("classifier", "Cross-entropy"), ("pitch-diverse", "Pitch-diverse SupCon"))
        if (r := result.get(key)) is not None
    ))


def summarize_folds(root):
    completed = {}
    used = set()
    for i in range(4):
        fold = root / f"fold-{i}"
        models = {k: fold / k for k in ("supcon", "classifier")}
        if not all((p / "metrics.json").is_file() for p in models.values()):
            continue
        manifest = read(fold / "splits.json")
        train, dev, test = (set(manifest["instruments"][split]) for split in ("train", "dev", "test"))
        if train & dev or train & test or dev & test or used & test or len(test) != 80:
            raise ValueError(f"Invalid instrument fold {i}")
        used.update(test)
        matched = {k: read(folder / "metrics.json") for k, folder in models.items()}
        if matched["supcon"]["mfcc"] != matched["classifier"]["mfcc"]:
            raise ValueError(f"Unexpected baseline mismatch in fold {i}")
        completed[i] = {"clips": manifest["clips"], "heldout_instruments": sorted(test),
                        "supcon": matched["supcon"]["cnn"], "classifier": matched["classifier"]["cnn"],
                        "mfcc": matched["supcon"]["mfcc"],
                        "manifest_sha256": sha(fold / "splits.json")}
    aggregate = {k: mean(r[k]["mAP"] for r in completed.values())
                 for k in ("supcon", "classifier", "mfcc")} if completed else {}
    return {"folds": completed, "average_mAP": aggregate}


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folders = {key: args.root / key for key in ("cap24", "cap96", "full")}
    folders["full-long"] = args.root / "budget/full-long"
    folders["full-classifier"] = args.root / "budget/full-classifier"
    folders["full-pitch"] = args.root / "budget/full-pitch"
    folders.update({k: args.root / "methods" / k for k in ("classifier", "pitch-diverse")})
    result = {key: summarize(folder) for key, folder in folders.items()
              if (folder / "metrics.json").is_file() and (folder / "pitch.json").is_file()}
    stability = {}
    for label, root in folders.items():
        path = args.root / "budget" / f"seeds-{label}"
        if all((path / f"seed-{s}.json").is_file() for s in (467, 2027)):
            ap = {s: read(path / f"seed-{s}.json")["best"]["mAP"] for s in (467, 2027)}
            ap[1337] = read(root / "temp-0.2.json")["best"]["mAP"]
            stability[label] = {"dev_mAP_by_seed": ap, "mean": mean(ap.values()), "sd": stdev(ap.values())}
    path = args.root / "budget/full-seeds"
    if "full-long" in result and all((path / f"seed-{s}.json").is_file() for s in (467, 2027)):
        ap = {s: read(path / f"seed-{s}.json")["best"]["mAP"] for s in (467, 2027)}
        ap[1337] = result["full-long"]["dev_mAP"]
        stability["full-long"] = {"dev_mAP_by_seed": ap, "mean": mean(ap.values()), "sd": stdev(ap.values())}
    pairs = {
        f"{a}_minus_{b}": (folders[a], folders[b])
        for a, b in (("cap96", "cap24"), ("full", "cap96"), ("full-long", "full"), ("cap96", "classifier"),
                     ("pitch-diverse", "cap96"), ("full-long", "full-classifier"),
                     ("full-pitch", "full-long")) if a in result and b in result
    }
    write_json(args.out / "summary.json", {"variants": result, "fixed_temperature_seed_check": stability,
                                           "instrument_bootstrap": verify_bootstrap(args.original, pairs),
                                           "within_train_folds": summarize_folds(args.root / "folds")})
    write_tables(args.out, result)
    print({key: (r["dev_mAP"], r["test"]["mAP"], r["different_pitch"]["mAP"]) for key, r in result.items()})


if __name__ == "__main__":
    main()
