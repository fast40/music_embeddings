import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

PATCH = 16
SEPARATOR = "ZZZZZZ"
SEPARATORS_PER_CLIP = 5
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def index_to_code(i):
    a, b = divmod(i, len(ALPHABET))
    return ALPHABET[a] + ALPHABET[b]


def load_mel(path, sample_rate=16000):
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz, got {sr}")
    waveform = torch.from_numpy(samples).T
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=1024, win_length=1024, hop_length=256, n_mels=80
    )(waveform)
    db = torchaudio.transforms.AmplitudeToDB(top_db=80)(mel)
    return db.squeeze(0)


def patching(db, patch=PATCH):
    freq_blocks = db.shape[0] // patch
    time_blocks = db.shape[1] // patch
    blocks = db[: freq_blocks * patch, : time_blocks * patch]
    blocks = blocks.unfold(1, patch, patch).unfold(0, patch, patch)
    return blocks.permute(1, 0, 2, 3).reshape(-1, patch * patch)


def kmeans(data, k, iters, seed=0, chunk=16384):
    generator = torch.Generator().manual_seed(seed)
    n = data.shape[0]
    centroids = data[torch.randperm(n, generator=generator)[:k]].clone()
    assignments = torch.empty(n, dtype=torch.long)
    for _ in range(iters):
        for start in range(0, n, chunk):
            block = data[start : start + chunk]
            assignments[start : start + chunk] = torch.cdist(block, centroids).argmin(1)
        sums = torch.zeros_like(centroids)
        counts = torch.zeros(k)
        sums.index_add_(0, assignments, data)
        counts.index_add_(0, assignments, torch.ones(n))
        empty = counts == 0
        if empty.any():
            draws = torch.randperm(n, generator=generator)[: int(empty.sum())]
            sums[empty] = data[draws]
            counts[empty] = 1
        centroids = sums / counts[:, None]
    return centroids


def quantize(patches, centroids, mean, std, chunk=4096):
    normed = (patches - mean) / std
    out = torch.empty(normed.shape[0], dtype=torch.long)
    for start in range(0, normed.shape[0], chunk):
        block = normed[start : start + chunk]
        out[start : start + chunk] = torch.cdist(block, centroids).argmin(1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/nsynth-test")
    parser.add_argument("--workdir", default="runs/audio_words")
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--max-per-instrument", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.k > len(ALPHABET) ** 2:
        raise ValueError("k must be <= 676 for two-letter codes")

    data_dir = Path(args.data_dir)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    examples = json.loads((data_dir / "examples.json").read_text())
    by_instrument = {}
    for note in sorted(examples):
        meta = examples[note]
        by_instrument.setdefault(meta["instrument_str"], []).append(note)

    instruments = sorted(by_instrument)
    fit_instruments = set(instruments[::2])
    eval_instruments = set(instruments[1::2])
    if args.max_per_instrument:
        for notes in by_instrument.values():
            del notes[args.max_per_instrument :]

    records = []
    fit_patches = []
    t0 = time.time()
    for instrument in tqdm(instruments, desc="clips"):
        split = "fit" if instrument in fit_instruments else "eval"
        for note in by_instrument[instrument]:
            db = load_mel(data_dir / "audio" / f"{note}.wav")
            patches = patching(db)
            if split == "fit":
                fit_patches.append(patches)
            records.append(
                {
                    "note": note,
                    "instrument": instrument,
                    "split": split,
                    "patches": patches,
                }
            )
    print(f"loaded {len(records)} clips in {time.time() - t0:.1f}s")

    fit_matrix = torch.cat(fit_patches)
    mean = fit_matrix.mean(0)
    std = fit_matrix.std(0).clamp_min(1e-5)
    normed_fit = (fit_matrix - mean) / std
    print(f"fit patches {tuple(fit_matrix.shape)}; running k-means k={args.k}")
    t0 = time.time()
    centroids = kmeans(normed_fit, args.k, args.iters, seed=args.seed)
    print(f"k-means done in {time.time() - t0:.1f}s")

    codes = [index_to_code(i) for i in range(args.k)]
    corpus_lines = []
    for record in tqdm(records, desc="tokens"):
        record["tokens"] = quantize(record.pop("patches"), centroids, mean, std).tolist()
        if record["split"] == "fit":
            words = [codes[t] for t in record["tokens"]]
            words.extend([SEPARATOR] * SEPARATORS_PER_CLIP)
            corpus_lines.append(" ".join(words))

    (workdir / "audio_tokens.txt").write_text("\n".join(corpus_lines) + "\n")
    torch.save(
        {
            "centroids": centroids,
            "mean": mean,
            "std": std,
            "codes": codes,
            "separator": SEPARATOR,
        },
        workdir / "codebook.pt",
    )
    torch.save(
        {
            "records": records,
            "fit_instruments": sorted(fit_instruments),
            "eval_instruments": sorted(eval_instruments),
            "patch": PATCH,
        },
        workdir / "clips.pt",
    )
    n_tokens = sum(len(r["tokens"]) for r in records if r["split"] == "fit")
    print(
        f"wrote {workdir/'audio_tokens.txt'}: {len(corpus_lines)} fit clips, "
        f"{n_tokens} tokens, vocab {args.k} + separator"
    )
    print(
        f"instruments: {len(fit_instruments)} fit / {len(eval_instruments)} eval; "
        f"{sum(1 for r in records if r['split'] == 'eval')} eval clips"
    )


if __name__ == "__main__":
    main()
