import argparse
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm


def clip_embeddings(records, weights, stoi, codes):
    out = []
    for record in tqdm(records, desc="audio-word embed"):
        rows = [stoi[codes[t]] for t in record["tokens"] if codes[t] in stoi]
        out.append(weights[rows].mean(0))
    emb = torch.stack(out)
    return emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def mfcc_embeddings(records, data_dir):
    transform = torchaudio.transforms.MFCC(
        sample_rate=16000,
        n_mfcc=20,
        melkwargs={"n_fft": 1024, "hop_length": 256, "n_mels": 80},
    )
    out = []
    for record in tqdm(records, desc="mfcc embed"):
        samples, _ = sf.read(
            data_dir / "audio" / f"{record['note']}.wav",
            dtype="float32",
            always_2d=True,
        )
        wave = torch.from_numpy(samples).T
        mfcc = transform(wave).squeeze(0)
        out.append(torch.cat([mfcc.mean(1), mfcc.std(1)]))
    emb = torch.stack(out)
    return emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def rank_neighbors(emb):
    """Return the cosine ranking without the query itself (unit-norm input)."""
    if emb.ndim != 2 or not torch.isfinite(emb).all():
        raise ValueError("expected a finite embedding matrix")
    emb = emb.float()
    sims = emb @ emb.T
    if not torch.isfinite(sims).all():
        raise ValueError("nonfinite similarities")
    sims.fill_diagonal_(float("-inf"))
    return sims.argsort(dim=1, descending=True, stable=True)[:, :max(0, len(emb) - 1)]


def evaluate(emb, labels, k_values=(1, 5, 10)):
    order = rank_neighbors(emb)
    labels = torch.as_tensor(labels, device=emb.device)
    if labels.shape != (len(emb),):
        raise ValueError("expected one label per embedding")
    ranked_labels = labels[order]
    relevance = ranked_labels == labels[:, None]
    positives = relevance.sum(1)
    valid = positives > 0
    relevance = relevance[valid].float()
    positives = positives[valid]
    hits = relevance.cumsum(1)
    precision = hits / torch.arange(1, relevance.shape[1] + 1, device=emb.device)
    ap = (precision * relevance).sum(1) / positives
    metrics = {"mAP": ap.mean().item(), "queries": int(valid.sum())}
    for k in k_values:
        topk = relevance[:, :k]
        metrics[f"P@{k}"] = topk.sum(1).div(min(k, order.shape[1])).mean().item()
    metrics["R@10"] = relevance[:, :10].sum(1).div(positives).mean().item()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", default="runs/audio_words")
    parser.add_argument("--data-dir", default="data/nsynth-test")
    args = parser.parse_args()

    workdir = Path(args.workdir)
    data_dir = Path(args.data_dir)
    meta = torch.load(workdir / "clips.pt", weights_only=False)
    book = torch.load(workdir / "codebook.pt", weights_only=False)
    model = torch.load(workdir / "embeddings.pt", weights_only=False)
    stoi = torch.load(str(workdir / "embeddings.pt") + ".stoi", weights_only=False)

    records = [r for r in meta["records"] if r["split"] == "eval"]
    labels = torch.tensor(
        [meta["eval_instruments"].index(r["instrument"]) for r in records]
    )
    print(f"eval clips {len(records)}, instruments {labels.unique().numel()}")

    word_emb = clip_embeddings(records, model.weight.detach(), stoi, book["codes"])
    word_metrics = evaluate(word_emb, labels)
    print("audio-word skip-gram:", word_metrics)

    mfcc_emb = mfcc_embeddings(records, data_dir)
    mfcc_metrics = evaluate(mfcc_emb, labels)
    print("mfcc mean+std kNN:   ", mfcc_metrics)


if __name__ == "__main__":
    main()
