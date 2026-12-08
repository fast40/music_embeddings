"""Build LaTeX tables and an inspectable retrieval example from a frozen run."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from music_embeddings.audio_corpus import load_mel
from music_embeddings.retrieval import rank_neighbors

NAMES = {"cnn": "CNN + SupCon", "mfcc": "MFCC", "audio_words": "Audio-words"}
METRICS = ("mAP", "P@1", "P@5", "P@10", "R@10")
ROW_END = r" \\" + "\n"


def read(path):
    return json.loads(path.read_text())


def tables(run, out):
    results = read(run / "metrics.json")
    analysis = read(run / "analysis.json")
    selection = read(run / "selection.json")
    manifest = read(run / "splits.json")
    rows = [" & ".join((NAMES[method], *(f"{m[key]:.3f}" for key in METRICS)))
            for method, m in results.items()]
    (out / "held-out.tex").write_text(ROW_END.join(rows) + ROW_END)
    rows = [" & ".join((f"{c['config']['temperature']:g}", str(c["best"]["epoch"]),
                       f"{c['best']['mAP']:.3f}", f"{c['best']['P@1']:.3f}"))
            for c in selection["candidates"]]
    (out / "dev.tex").write_text(ROW_END.join(rows) + ROW_END)
    families = analysis["held_out_by_family"]
    rows = [" & ".join((fam.title(), str(families["cnn"][fam]["n"]),
                       *(f"{family[fam]['p1']:.3f}" for family in families.values())))
            for fam in families["cnn"]]
    (out / "families.tex").write_text(ROW_END.join(rows) + ROW_END)
    for split in ("train", "dev", "test"):
        print(split, manifest["clips"][split], len(manifest["instruments"][split]))
    print("dev:", [(c["config"]["temperature"], c["best"]) for c in selection["candidates"]])
    print("held-out:", results)
    return analysis, manifest


def example(run, data, out, analysis, manifest):
    dev_sample = analysis["dev_sample"]
    wrong_in_top5 = sum(any(r["instrument"] != e["query"]["instrument"] for r in e["top5"])
                        for e in dev_sample)
    same_pitch_top1 = sum(e["query"]["pitch"] == e["top5"][0]["pitch"] for e in dev_sample)
    dev_match = sum(e["correct"] for e in dev_sample)
    rows = manifest["records"]["test"]
    emb = torch.load(run / "test_embeddings.pt", map_location="cpu", weights_only=True)
    pair = analysis["held_out_cnn_confusions"][0]
    order = rank_neighbors(emb["cnn"])
    for row, neighbors in zip(rows, order.tolist(), strict=True):
        wrong = rows[neighbors[0]]
        if (row["instrument"], wrong["instrument"]) == (pair["query"], pair["neighbor"]):
            correct_rank, correct = next((rank, rows[j]) for rank, j in enumerate(neighbors, 1)
                                         if row["instrument"] == rows[j]["instrument"])
            break
    else:
        raise ValueError("Expected the saved confusion pair in the embedding ranking")
    evidence = {"dev_queries": len(dev_sample), "dev_top1_correct": dev_match,
                "dev_top1_same_pitch": same_pitch_top1, "dev_with_wrong_in_top5": wrong_in_top5,
                "query": row, "rank1": wrong, "first_correct": correct,
                "first_correct_rank": correct_rank, "pair_count": pair["count"]}
    (out / "example.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("example:", evidence)
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 4.5), sharex=True, sharey=True,
                             layout="constrained")
    # A common color scale lets the panels show relative energy across clips.
    arrays = [load_mel(data / "audio" / f"{r['note']}.wav") for r in (row, wrong, correct)]
    peak = max(x.max().item() for x in arrays)
    for ax, record, label, img in zip(axes, (row, wrong, correct),
                                      ("Query", "Rank 1 (wrong)", f"Rank {correct_rank} (correct)"), arrays):
        im = ax.imshow(img, origin="lower", aspect="auto", extent=(0, 4, 0, 80),
                       vmin=peak - 70, vmax=peak, cmap="magma")
        ax.set_title(f"{label}: {record['instrument']} (pitch {record['pitch']})", fontsize=9)
        ax.set_ylabel("Mel bin", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Time (seconds)", fontsize=8)
    fig.colorbar(im, ax=axes, label="Log-Mel power (dB)")
    fig.savefig(out / "example.png", dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--example-data", type=Path, help="Generate the spectrogram and example JSON")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    analysis, manifest = tables(args.run, args.out)
    if args.example_data is not None:
        example(args.run, args.example_data, args.out, analysis, manifest)


if __name__ == "__main__":
    main()
