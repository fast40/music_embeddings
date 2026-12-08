"""Instrument-disjoint NSynth subset: prepare, tune, freeze, then score."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from music_embeddings.audio_corpus import load_mel
from music_embeddings.retrieval import clip_embeddings, evaluate, mfcc_embeddings, rank_neighbors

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


def scale_splits(data, nsynth_train, run, train_cap, dev_cap):
    """Reserve official test for this fit; assign dev from official train by ID."""
    by_split = {}
    for name, src in (("fit", nsynth_train), ("test", data)):
        groups = defaultdict(list)
        for note, meta in sorted(json.loads((src / "examples.json").read_text()).items()):
            groups[meta["instrument_str"]].append({
                "note": note, "instrument": meta["instrument_str"],
                "family": meta["instrument_family_str"], "pitch": meta["pitch"],
            })
        by_split[name] = groups
    fit = {i: rows for i, rows in by_split["fit"].items() if len(rows) >= 10}
    test = by_split["test"]
    if len(test) != 53 or sum(map(len, test.values())) != 4096 or fit.keys() & test.keys():
        raise ValueError("Expected 53 test instruments disjoint from the official train split")
    rng = random.Random(SEED)
    dev = set(rng.sample(sorted(fit), round(0.12 * len(fit))))
    instruments = {"train": sorted(fit.keys() - dev), "dev": sorted(dev), "test": sorted(test)}
    splits = {}
    for split, inst in instruments.items():
        groups = test if split == "test" else fit
        source = data if split == "test" else nsynth_train
        cap = {"train": train_cap, "dev": dev_cap}.get(split)
        rows = []
        for key in inst:
            selected = groups[key]
            if cap is not None and len(selected) > cap:
                selected = sorted(rng.sample(selected, cap), key=lambda r: r["note"])
            rows.extend(selected)
        for row in rows:
            if not (source / "audio" / f"{row['note']}.wav").is_file():
                raise FileNotFoundError(row["note"])
        splits[split] = rows
    manifest = {"source": "nsynth-train and nsynth-test", "seed": SEED,
                "cap": {"train": train_cap, "dev": dev_cap}, "filter": {"fit_min_clips": 10},
                "instruments": instruments, "records": splits,
                "clips": {s: len(rows) for s, rows in splits.items()}}
    write_json(run / "splits.json", manifest)
    print(manifest["clips"], {k: len(v) for k, v in instruments.items()}, flush=True)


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


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for i, (before, after) in enumerate(zip((1, 32, 64, 128), (32, 64, 128, 128))):
            blocks += [nn.Conv2d(before, after, 3, stride=2 if i == 0 else 1,
                                 padding=1, bias=False), nn.BatchNorm2d(after),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((2, 4)))
        self.linear = nn.Linear(128 * 2 * 4, 128)

    def forward(self, x):
        x = x.unsqueeze(1).contiguous(memory_format=torch.channels_last)
        return F.normalize(self.linear(self.features(x).flatten(1)).float(), dim=1)


def supcon(z, y, temperature):
    mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    same = y[:, None].eq(y) & ~mask
    counts = same.sum(1)
    logits = (z.float() @ z.float().T) / temperature
    normalizer = logits.masked_fill(mask, -torch.inf).logsumexp(dim=1)
    positive_mean = logits.masked_fill(~same, 0).sum(1) / counts
    return (normalizer - positive_mean).mean()


def balanced_batches(y, seed, n_steps, instruments=16, clips=8, pitches=None):
    groups = defaultdict(list)
    for idx, label in enumerate(y.tolist()):
        groups[label].append(idx)
    rng = random.Random(seed)
    classes = sorted(groups)
    if len(classes) < instruments or min(map(len, groups.values())) < clips:
        raise ValueError("Not enough instruments or distinct clips for balanced sampling")
    if pitches is not None:
        pitch_groups = defaultdict(lambda: defaultdict(list))
        for label, indices in groups.items():
            for idx in indices:
                pitch_groups[label][pitches[idx]].append(idx)

        def choose(label):
            by_pitch = pitch_groups[label]
            ordered = rng.sample(sorted(by_pitch), min(clips, len(by_pitch)))
            selected = [rng.choice(by_pitch[p]) for p in ordered]
            if len(selected) < clips:
                seen = set(selected)
                selected += rng.sample([i for i in groups[label] if i not in seen], clips - len(selected))
            return selected

        return [sum([choose(c) for c in rng.sample(classes, instruments)], [])
                for _ in range(n_steps)]
    return [sum([rng.sample(groups[c], clips) for c in rng.sample(classes, instruments)], [])
            for _ in range(n_steps)]


def normalize(x, stats):
    return (x.float() - stats[0]) / stats[1]


def train_stats(x):
    """Global train-only moments without a full float32 copy of a large cache."""
    if x.numel() < 30_000_000:
        x32 = x.float()
        return x32.mean().item(), x32.std().item()
    moments = [torch.var_mean(block.float(), correction=0) for block in x.split(256)]
    counts = [block.numel() for block in x.split(256)]
    vars_, means = (torch.stack(items).double() for items in zip(*moments, strict=True))
    weights = torch.tensor(counts, dtype=torch.float64, device=x.device)
    mean = (means * weights).sum() / weights.sum()
    var = ((vars_ + (means - mean).square()) * weights).sum() / (weights.sum() - 1)
    return mean.item(), var.sqrt().item()


@torch.inference_mode()
def embeddings(model, x, stats):
    model.eval()
    return torch.cat([model(normalize(chunk, stats)) for chunk in x.split(128)])


def train(run, temperature, epochs, smoke=False, seed=SEED, steps_per_epoch=None,
          bounded_stats=False, objective="supcon", learning_rate=0.001, trial=None,
          pitch_diverse=False):
    start = time.monotonic()
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    x, y, rows = read_split(run, "train", device)
    if smoke:
        chosen = torch.tensor(balanced_batches(y, SEED, 1, 4, 8)[0], device=device)
        x, y = x[chosen], y[chosen]
    else:
        dev_x, dev_y, _ = read_split(run, "dev", device)
    if bounded_stats:
        stats = train_stats(x)
    else:
        x32 = x.float()
        stats = (x32.mean().item(), x32.std().item())
        del x32
    model = Encoder().to(device, memory_format=torch.channels_last)
    classifier = nn.Linear(128, int(y.max()) + 1).to(device) if objective == "cross-entropy" else None
    params = list(model.parameters()) + ([] if classifier is None else list(classifier.parameters()))
    opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.0001)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    steps = 40 if smoke else (steps_per_epoch or math.ceil(len(x) / 128))
    best = None
    name = trial or f"temp-{temperature:g}"
    config = {"temperature": temperature, "epochs": epochs, "seed": seed, "steps_per_epoch": steps,
              "instruments_per_batch": 16, "clips_per_instrument": 8,
              "learning_rate": learning_rate, "weight_decay": 0.0001, "amp": amp,
              "torch": torch.__version__, "device": device, "stats": stats,
              "bounded_stats": bounded_stats, "objective": objective, "pitch_diverse": pitch_diverse,
              "classifier_logit_scale": 16 if classifier is not None else None,
              "manifest_sha256": sha(run / "splits.json")}
    logs = []
    if smoke:
        before = evaluate(embeddings(model, x, stats), y)["mAP"]
    pitches = [row["pitch"] for row in rows] if pitch_diverse else None
    for ep in range(1, epochs + 1):
        model.train()
        batches = ([list(range(len(x)))] * steps if smoke
                   else balanced_batches(y, seed + ep, steps, pitches=pitches))
        for batch in batches:
            ix = torch.tensor(batch, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=amp):
                z = model(normalize(x[ix], stats))
                logits = classifier(z) if classifier is not None else None
            loss = (supcon(z, y[ix], temperature) if logits is None
                    else F.cross_entropy(16 * logits.float(), y[ix]))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if smoke:
            after = evaluate(embeddings(model, x, stats), y)["mAP"]
            result = {"examples": len(x), "instruments": 4, "steps": steps,
                      "before_mAP": before, "after_mAP": after, "final_loss": loss.item()}
            write_json(run / "smoke.json", result)
            print(result, flush=True)
            if after <= before or after < 0.9:
                raise RuntimeError("CNN failed the small training subset sanity check")
            return
        epoch = {"epoch": ep, "train_last_loss": loss.item(),
                 "seconds": round(time.monotonic() - start, 2),
                 **evaluate(embeddings(model, dev_x, stats), dev_y)}
        logs.append(epoch)
        if best is None or epoch["mAP"] > best["mAP"]:
            best = epoch
            torch.save({"weights": model.state_dict(), "stats": stats, "epoch": ep,
                        "manifest_sha256": config["manifest_sha256"]}, run / f"{name}.pt")
        print(name, epoch, flush=True)
    if best is None:
        raise ValueError("expected at least one epoch")
    write_json(run / f"{name}.json", {"config": config, "best": best, "epochs": logs})


def freeze_named(run, trials):
    if (run / "metrics.json").exists():
        raise RuntimeError("Held-out scores already exist. Freeze only before evaluation.")
    candidates = []
    for name in trials:
        result = json.loads((run / f"{name}.json").read_text())
        result["weights"] = f"{name}.pt"
        result["weights_sha256"] = sha(run / result["weights"])
        candidates.append(result)
    digest = sha(run / "splits.json")
    if len(candidates) < 2 or any(c["config"]["manifest_sha256"] != digest for c in candidates):
        raise ValueError("Freeze needs at least two runs on the current manifest")
    chosen = max(candidates, key=lambda c: c["best"]["mAP"])
    result = {"selection": "highest query-averaged dev mAP, first on exact ties",
              "chosen": chosen, "candidates": candidates}
    write_json(run / "selection.json", result)
    print({"chosen": chosen["weights"], "epoch": chosen["best"]["epoch"],
           "dev_mAP": chosen["best"]["mAP"]}, flush=True)


def freeze(run, temps):
    freeze_named(run, [f"temp-{temp:g}" for temp in temps])


def reused_audio_words(audio_words, rows):
    # These are the project's trusted local legacy artifacts, including an nn.Embedding object.
    def load(name):
        return torch.load(audio_words / name, map_location="cpu", weights_only=False)
    meta = load("clips.pt")
    old = {r["note"]: r for r in meta["records"] if r["split"] == "eval"}
    if set(old) != {r["note"] for r in rows} or any(old[r["note"]]["instrument"] != r["instrument"] for r in rows):
        raise ValueError("Saved audio-word gallery does not match the held-out manifest")
    weight = load("embeddings.pt").weight.detach()
    return clip_embeddings([old[r["note"]] for r in rows], weight,
                           load("embeddings.pt.stoi"), load("codebook.pt")["codes"])


def nearest(emb):
    return rank_neighbors(emb)[:, 0].tolist()


def score(data, run, audio_words):
    selected = json.loads((run / "selection.json").read_text())["chosen"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = run / selected["weights"]
    if sha(path) != selected["weights_sha256"]:
        raise ValueError("Frozen checkpoint changed")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt["manifest_sha256"] != sha(run / "splits.json"):
        raise ValueError("Frozen checkpoint uses a different manifest")
    model = Encoder().to(device, memory_format=torch.channels_last)
    model.load_state_dict(ckpt["weights"])
    x, y, rows = read_split(run, "test", device)
    y = y.cpu()
    all_emb = {"cnn": embeddings(model, x, ckpt["stats"]).cpu(),
               "mfcc": mfcc_embeddings(rows, data)}
    if audio_words is not None:
        all_emb["audio_words"] = reused_audio_words(audio_words, rows)
    metrics = {name: evaluate(z, y) for name, z in all_emb.items()}
    by_family, confusions = {}, Counter()
    for name, z in all_emb.items():
        counts = defaultdict(lambda: [0, 0])
        for row, j in zip(rows, nearest(z), strict=True):
            match = row["instrument"] == rows[j]["instrument"]
            counts[row["family"]][0] += int(match)
            counts[row["family"]][1] += 1
            if name == "cnn" and not match:
                confusions[row["instrument"], rows[j]["instrument"]] += 1
        by_family[name] = {f: {"p1": hits / n, "hits": hits, "n": n}
                           for f, (hits, n) in sorted(counts.items())}
    dev_x, _, dev_rows = read_split(run, "dev", device)
    dev_emb = embeddings(model, dev_x, ckpt["stats"]).cpu()
    ranking = rank_neighbors(dev_emb)[:, :5].tolist()
    sample = random.Random(SEED).sample(range(len(dev_rows)), min(32, len(dev_rows)))
    dev_sample = []
    for i in sample:
        top = [dev_rows[j] for j in ranking[i]]
        dev_sample.append({"query": dev_rows[i], "top5": top,
                           "correct": dev_rows[i]["instrument"] == top[0]["instrument"]})
    errors = {"dev_sample_rule": "32 uniform queries without replacement, seed 1337",
              "dev_sample": dev_sample, "held_out_by_family": by_family,
              "held_out_cnn_confusions": [{"query": a, "neighbor": b, "count": n}
                                          for (a, b), n in confusions.most_common(12)]}
    write_json(run / "analysis.json", errors)
    torch.save(all_emb, run / "test_embeddings.pt")
    write_json(run / "metrics.json", metrics)
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("split")
    scale = sub.add_parser("scale-split")
    scale.add_argument("--nsynth-train", type=Path, required=True)
    scale.add_argument("--train-cap", type=int, default=24)
    scale.add_argument("--dev-cap", type=int, default=20)
    sub.add_parser("smoke")
    prep = sub.add_parser("prepare")
    prep.add_argument("splits", nargs="+", choices=("train", "dev", "test"))
    fit = sub.add_parser("train")
    fit.add_argument("--temperature", type=float, required=True)
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--seed", type=int, default=SEED)
    fit.add_argument("--steps-per-epoch", type=int)
    fit.add_argument("--bounded-stats", action="store_true")
    fit.add_argument("--objective", choices=("supcon", "cross-entropy"), default="supcon")
    fit.add_argument("--learning-rate", type=float, default=0.001)
    fit.add_argument("--trial")
    fit.add_argument("--pitch-diverse", action="store_true")
    select = sub.add_parser("freeze")
    select.add_argument("temperatures", type=float, nargs="+")
    named = sub.add_parser("freeze-trials")
    named.add_argument("trials", nargs="+")
    ev = sub.add_parser("score")
    ev.add_argument("--audio-words", type=Path)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.command == "split":
        make_splits(args.data, args.run)
    elif args.command == "scale-split":
        scale_splits(args.data, args.nsynth_train, args.run, args.train_cap, args.dev_cap)
    elif args.command == "prepare":
        precompute(args.data, args.run, args.splits)
    elif args.command == "smoke":
        train(args.run, 0.1, 1, smoke=True)
    elif args.command == "train":
        if args.epochs <= 0 or (args.steps_per_epoch is not None and args.steps_per_epoch <= 0):
            parser.error("epochs and steps per epoch must be positive")
        if args.learning_rate <= 0 or args.temperature <= 0:
            parser.error("learning rate and temperature must be positive")
        if args.trial and not args.trial.replace("-", "").replace(".", "").isalnum():
            parser.error("trial must be a simple name")
        train(args.run, args.temperature, args.epochs, seed=args.seed,
              steps_per_epoch=args.steps_per_epoch, bounded_stats=args.bounded_stats,
              learning_rate=args.learning_rate, objective=args.objective, trial=args.trial,
              pitch_diverse=args.pitch_diverse)
    elif args.command == "freeze":
        freeze(args.run, args.temperatures)
    elif args.command == "freeze-trials":
        freeze_named(args.run, args.trials)
    elif args.command == "score":
        score(args.data, args.run, args.audio_words)


if __name__ == "__main__":
    main()
