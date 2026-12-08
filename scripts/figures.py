"""Report figures.

  dev_curves.png   dev mAP per epoch for the given runs
  failure_<i>.png  log-mel of a failed query, its wrong top-1, and its best-ranked correct match
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def dev_curves(runs, out):
    fig, ax = plt.subplots(figsize=(5, 3))
    for run in runs:
        h = json.loads((Path(run) / "history.json").read_text())
        ax.plot([r["epoch"] for r in h], [r["dev_mAP"] for r in h], label=Path(run).name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("dev mAP")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("wrote", out)


def scaling(runs, mfcc_metrics, out):
    pts = []
    for run in runs:
        m = json.loads((Path(run) / "metrics.json").read_text())
        pts.append((m["sizes"]["train"]["instruments"], m["best_dev_mAP"], m["test"]["mAP"]))
    pts.sort()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([p[0] for p in pts], [p[2] for p in pts], "o-", label="classifier CNN, test (53 instr.)")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "s--", label="classifier CNN, dev (114 instr.)")
    if mfcc_metrics:
        ax.axhline(json.loads(Path(mfcc_metrics).read_text())["test"]["mAP"], color="gray", ls=":", label="MFCC, test")
    ax.set_xscale("log")
    ax.set_xlabel("number of training instruments (log scale)")
    ax.set_ylabel("mAP")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("wrote", out)


def failure_panels(emb_path, cache, notes, out_dir):
    d = torch.load(emb_path, weights_only=False)
    emb, meta = d["emb"].float(), d["meta"]
    mels = np.load(f"{cache}.npy", mmap_mode="r")
    row_of = {r["note"]: i for i, r in enumerate(json.loads(Path(f"{cache}.json").read_text()))}
    pos = {m["note"]: i for i, m in enumerate(meta)}
    sims = emb @ emb.T
    sims.fill_diagonal_(float("-inf"))
    for k, note in enumerate(notes):
        q = pos[note]
        order = sims[q].argsort(descending=True).tolist()
        wrong = order[0]
        rank_ok, right = next((r, i) for r, i in enumerate(order) if meta[i]["instrument"] == meta[q]["instrument"])
        panels = [(q, "query"), (wrong, f"top-1 (wrong), cos {sims[q, wrong]:.3f}"),
                  (right, f"first correct, rank {rank_ok + 1}, cos {sims[q, right]:.3f}")]
        imgs = [mels[row_of[meta[i]["note"]]].astype(np.float32) for i, _ in panels]
        lo, hi = min(x.min() for x in imgs), max(x.max() for x in imgs)
        fig, axes = plt.subplots(len(panels), 1, figsize=(5, 5.5), sharex=True)
        for ax, (i, label), img in zip(axes, panels, imgs):
            im = ax.imshow(img, origin="lower", aspect="auto", extent=[0, 4, 0, 80],
                           cmap="magma", vmin=lo, vmax=hi)
            ax.set_title(f"{label}: {meta[i]['note']}", fontsize=8)
            ax.set_ylabel("mel bin", fontsize=7)
        axes[-1].set_xlabel("time (s)")
        fig.colorbar(im, ax=axes, label="dB")
        out = Path(out_dir) / f"failure_{k}.png"
        fig.savefig(out, dpi=200)
        print("wrote", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--embeddings", default="")
    p.add_argument("--cache", default="runs/cache/test")
    p.add_argument("--notes", nargs="*", default=[])
    p.add_argument("--scaling-runs", nargs="*", default=[])
    p.add_argument("--mfcc-metrics", default="")
    p.add_argument("--out", default="results/figures")
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.runs:
        dev_curves(args.runs, Path(args.out) / "dev_curves.png")
    if args.scaling_runs:
        scaling(args.scaling_runs, args.mfcc_metrics, Path(args.out) / "scaling.png")
    if args.embeddings and args.notes:
        failure_panels(args.embeddings, args.cache, args.notes, args.out)


if __name__ == "__main__":
    main()
