"""Compare which layer of a trained classifier makes the best retrieval fingerprint.

  pooled   256-d mean-pooled conv features (what classifier.py uses)
  logits   N-way pre-softmax class scores
  probs    softmax over the N training instruments
"""

import argparse
import json
from pathlib import Path

import torch

from music_embeddings.classifier import CNN, load_cache, rows_for, to_gpu
from music_embeddings.retrieval import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--test-cache", default="runs/cache/test")
    args = p.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    ckpt = torch.load(run / "best.pt")
    device = torch.device("cuda")
    w = cfg.get("width", 1)
    model = CNN(ckpt["n_classes"], channels=tuple(c * w for c in (32, 64, 128, 256)), dropout=cfg["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    mels, index = load_cache(args.test_cache)
    rows = rows_for(index, {r["instrument"] for r in index})
    x, y, _ = to_gpu((mels, index, rows), device)

    feats = {"pooled": [], "logits": []}
    with torch.no_grad():
        for i in range(0, len(x), 512):
            xb = ((x[i : i + 512].float() - cfg["mean"]) / cfg["std"]).unsqueeze(1)
            e = model.embed(xb)
            feats["pooled"].append(e)
            feats["logits"].append(model.head(e))
    feats = {k: torch.cat(v).float() for k, v in feats.items()}
    feats["probs"] = feats["logits"].softmax(1)

    results = {}
    for name, f in feats.items():
        f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-8)
        results[name] = {"dim": f.shape[1], **evaluate(f, y)}
        print(name, json.dumps(results[name]))
    (run / "layer_check.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
