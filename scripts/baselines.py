"""Score MFCC (and audio-words, if a midterm workdir is given) with the fixed evaluator
and save embeddings in the same format as classifier.py, for scripts/analysis.py.

Outputs <out>/<name>/test_embeddings.pt and metrics.json for:
  mfcc_53        MFCC on all 53 test instruments (full protocol)
  mfcc_26        MFCC on the 26 mid-point eval instruments
  audioword_26   audio-word skip-gram on the 26 mid-point eval instruments
"""

import argparse
import json
from pathlib import Path

import torch

from music_embeddings.retrieval import clip_embeddings, evaluate, mfcc_embeddings


def save(out, name, emb, meta):
    labels_vocab = sorted({m["instrument"] for m in meta})
    labels = torch.tensor([labels_vocab.index(m["instrument"]) for m in meta])
    metrics = evaluate(emb, labels)
    d = Path(out) / name
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"emb": emb.cpu(), "meta": meta}, d / "test_embeddings.pt")
    (d / "metrics.json").write_text(json.dumps({"test": metrics, "clips": len(meta),
                                                "instruments": len(labels_vocab)}, indent=2))
    print(name, json.dumps(metrics))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/nsynth-test")
    p.add_argument("--test-cache", default="runs/cache/test")
    p.add_argument("--midterm-workdir", default="runs/midterm_rerun")
    p.add_argument("--out", default="runs/baselines")
    args = p.parse_args()

    meta = json.loads(Path(f"{args.test_cache}.json").read_text())
    instruments = sorted({m["instrument"] for m in meta})
    eval26 = set(instruments[1::2])

    emb = mfcc_embeddings(meta, Path(args.data_dir))
    save(args.out, "mfcc_53", emb, meta)
    keep = [i for i, m in enumerate(meta) if m["instrument"] in eval26]
    save(args.out, "mfcc_26", emb[keep], [meta[i] for i in keep])

    wd = Path(args.midterm_workdir)
    if (wd / "embeddings.pt").exists():
        clips = torch.load(wd / "clips.pt", weights_only=False)
        book = torch.load(wd / "codebook.pt", weights_only=False)
        model = torch.load(wd / "embeddings.pt", weights_only=False, map_location="cpu")
        stoi = torch.load(str(wd / "embeddings.pt") + ".stoi", weights_only=False)
        recs = [r for r in clips["records"] if r["split"] == "eval"]
        by_note = {m["note"]: m for m in meta}
        aw = clip_embeddings(recs, model.weight.detach().cpu(), stoi, book["codes"])
        save(args.out, "audioword_26", aw, [by_note[r["note"]] for r in recs])


if __name__ == "__main__":
    main()
