"""Error analysis for any saved embeddings file ({"emb": (N, D), "meta": [clip dicts]}).

Prints (and writes <file>.analysis.md):
  1. P@1 by instrument family of the query
  2. what kind of mistake the wrong top-1 neighbors are (same family? same pitch?)
  3. top confused instrument pairs (query instrument -> wrong top-1 instrument)
  4. a seeded random sample of failed queries with their top-3 neighbors
"""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("embeddings", nargs="+", help="test_embeddings.pt files")
    p.add_argument("--pairs", type=int, default=10)
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    for path in args.embeddings:
        d = torch.load(path, weights_only=False)
        emb, meta = d["emb"].float(), d["meta"]
        sims = emb @ emb.T
        sims.fill_diagonal_(float("-inf"))
        top = sims.topk(3, dim=1).indices
        out = [f"# Error analysis: `{path}`", "", f"{len(meta)} queries, "
               f"{len({m['instrument'] for m in meta})} instruments.", ""]

        # 1. P@1 by family
        fam_tot, fam_hit = Counter(), Counter()
        wrong = []
        for q, m in enumerate(meta):
            n = meta[top[q, 0]]
            fam_tot[m["family"]] += 1
            if n["instrument"] == m["instrument"]:
                fam_hit[m["family"]] += 1
            else:
                wrong.append(q)
        out += ["## P@1 by query family", "", "| family | queries | P@1 |", "|---|---|---|"]
        for f in sorted(fam_tot, key=lambda f: -fam_tot[f]):
            out.append(f"| {f} | {fam_tot[f]} | {fam_hit[f] / fam_tot[f]:.3f} |")
        out.append(f"| **all** | {len(meta)} | {1 - len(wrong) / len(meta):.3f} |")

        # 2. kinds of mistakes
        same_fam = sum(meta[top[q, 0]]["family"] == meta[q]["family"] for q in wrong)
        same_src = sum(meta[top[q, 0]]["source"] == meta[q]["source"] for q in wrong)
        same_pitch_wrong = sum(meta[top[q, 0]]["pitch"] == meta[q]["pitch"] for q in wrong)
        wrong_set = set(wrong)
        right = [q for q in range(len(meta)) if q not in wrong_set]
        same_pitch_right = sum(meta[top[q, 0]]["pitch"] == meta[q]["pitch"] for q in right)
        dp_wrong = [abs(meta[top[q, 0]]["pitch"] - meta[q]["pitch"]) for q in wrong]
        dp_right = [abs(meta[top[q, 0]]["pitch"] - meta[q]["pitch"]) for q in right]
        mean = lambda xs: sum(xs) / max(len(xs), 1)
        out += ["", "## What the wrong top-1 neighbors look like", "",
                f"- wrong top-1: {len(wrong)} of {len(meta)} queries",
                f"- same family as the query: {same_fam}/{len(wrong)} ({same_fam / max(len(wrong), 1):.0%})",
                f"- same source (acoustic/electronic/synthetic): {same_src}/{len(wrong)} ({same_src / max(len(wrong), 1):.0%})",
                f"- exact same pitch: wrong top-1 {same_pitch_wrong}/{len(wrong)} ({same_pitch_wrong / max(len(wrong), 1):.0%})"
                f" vs correct top-1 {same_pitch_right}/{len(right)} ({same_pitch_right / max(len(right), 1):.0%})",
                f"- mean |pitch difference| to top-1: wrong {mean(dp_wrong):.1f} vs correct {mean(dp_right):.1f} semitones"]

        # 3. confused pairs
        pairs = Counter((meta[q]["instrument"], meta[top[q, 0]]["instrument"]) for q in wrong)
        out += ["", f"## Top {args.pairs} confusions (query instrument → wrong top-1 instrument)", "",
                "| query instrument | retrieved instead | count |", "|---|---|---|"]
        for (a, b), c in pairs.most_common(args.pairs):
            out.append(f"| {a} | {b} | {c} |")

        # 4. sampled failures
        rng = random.Random(args.seed)
        sample = sorted(rng.sample(wrong, min(args.examples, len(wrong))))
        out += ["", f"## {len(sample)} randomly sampled failed queries (seed {args.seed})", "",
                "| query note | top-1 | top-2 | top-3 |", "|---|---|---|---|"]
        for q in sample:
            cells = [f"{meta[i]['note']} {'✓' if meta[i]['instrument'] == meta[q]['instrument'] else '✗'}"
                     for i in top[q].tolist()]
            out.append(f"| {meta[q]['note']} | " + " | ".join(cells) + " |")

        # 5. pitch robustness: rank only candidates at a DIFFERENT pitch from the query
        pitch = torch.tensor([m["pitch"] for m in meta])
        inst = {n: i for i, n in enumerate(sorted({m["instrument"] for m in meta}))}
        lab = torch.tensor([inst[m["instrument"]] for m in meta])
        aps, p1s = [], []
        for q in range(len(meta)):
            keep = pitch != pitch[q]
            s_q, rel = sims[q][keep], (lab[keep] == lab[q]).float()
            if rel.sum() == 0:
                continue
            rel = rel[s_q.argsort(descending=True)]
            prec = rel.cumsum(0) / torch.arange(1, len(rel) + 1)
            aps.append(((prec * rel).sum() / rel.sum()).item())
            p1s.append(rel[0].item())
        out += ["", "## Pitch robustness (gallery = only clips at a different pitch than the query)", "",
                f"- queries with a different-pitch positive: {len(aps)}",
                f"- mAP {mean(aps):.3f}, P@1 {mean(p1s):.3f}"]

        text = "\n".join(out) + "\n"
        print(text)
        Path(str(path) + ".analysis.md").write_text(text)


if __name__ == "__main__":
    main()
