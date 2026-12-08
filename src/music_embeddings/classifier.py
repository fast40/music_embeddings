"""Train a CNN instrument classifier, then use its pooled features as clip fingerprints.

Protocols (no tuning ever touches the final test instruments):
  midterm: NSynth test split only. Instruments sorted; [::2] fit, [1::2] eval (as in
           the midterm). Every 6th fit instrument is dev (5), the other 22 train.
  full:    train = NSynth train instruments minus a seeded dev holdout;
           dev  = held-out train instruments, capped at --dev-cap clips each;
           test = all 53 NSynth test instruments.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from music_embeddings.retrieval import evaluate


def load_cache(prefix):
    mels = np.load(f"{prefix}.npy", mmap_mode="r")
    index = json.loads(Path(f"{prefix}.json").read_text())
    return mels, index


def rows_for(index, instruments, cap=0, seed=0):
    instruments = set(instruments)
    by_inst = {}
    for i, r in enumerate(index):
        if r["instrument"] in instruments:
            by_inst.setdefault(r["instrument"], []).append(i)
    rng = random.Random(seed)
    rows = []
    for inst in sorted(by_inst):
        ids = by_inst[inst]
        if cap and len(ids) > cap:
            ids = sorted(rng.sample(ids, cap))
        rows.extend(ids)
    return rows


def make_splits(args):
    if args.protocol == "midterm":
        mels, index = load_cache(args.test_cache)
        instruments = sorted({r["instrument"] for r in index})
        fit, final = instruments[::2], instruments[1::2]
        dev = fit[::6]
        train = [i for i in fit if i not in dev]
        return {
            "train": (mels, index, rows_for(index, train)),
            "dev": (mels, index, rows_for(index, dev)),
            "test": (mels, index, rows_for(index, final)),
        }
    train_mels, train_index = load_cache(args.train_cache)
    dev_mels, dev_index = load_cache(args.dev_cache or args.train_cache)
    test_mels, test_index = load_cache(args.test_cache)
    instruments = sorted({r["instrument"] for r in train_index})
    split_seed = args.seed if args.split_seed is None else args.split_seed
    rng = random.Random(split_seed)
    dev = sorted(rng.sample(instruments, round(args.dev_frac * len(instruments))))
    train = [i for i in instruments if i not in set(dev)]
    if args.max_train_instruments:
        train = sorted(random.Random(split_seed).sample(train, args.max_train_instruments))
    test = sorted({r["instrument"] for r in test_index})
    assert not set(train) & set(test) and not set(dev) & set(test)
    return {
        "train": (train_mels, train_index, rows_for(train_index, train)),
        "dev": (dev_mels, dev_index, rows_for(dev_index, dev, cap=args.dev_cap, seed=split_seed)),
        "test": (test_mels, test_index, rows_for(test_index, test)),
    }


def to_gpu(split, device):
    mels, index, rows = split
    x = torch.from_numpy(np.ascontiguousarray(mels[rows])).to(device)  # fp16 (N, 80, 251)
    names = [index[r]["instrument"] for r in rows]
    vocab = sorted(set(names))
    y = torch.tensor([vocab.index(n) for n in names], device=device)
    return x, y, [index[r] for r in rows]


class CNN(nn.Module):
    def __init__(self, n_classes, channels=(32, 64, 128, 256), dropout=0.2):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers += [
                nn.Conv2d(c_in, c, 3, padding=1),
                nn.BatchNorm2d(c),
                nn.ReLU(),
                nn.Conv2d(c, c, 3, padding=1),
                nn.BatchNorm2d(c),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            c_in = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def embed(self, x):
        return self.body(x).mean(dim=(2, 3))  # (B, 256) fingerprint

    def forward(self, x):
        return self.head(self.embed(x))


def pitch_shift(x, max_shift):
    """Shift each spectrogram up/down by a random number of mel bins, padding with the minimum."""
    if max_shift == 0:
        return x
    out = torch.full_like(x, x.min().item())
    shifts = torch.randint(-max_shift, max_shift + 1, (x.shape[0],), device=x.device)
    for s in range(-max_shift, max_shift + 1):
        m = shifts == s
        if not m.any():
            continue
        if s > 0:
            out[m, s:, :] = x[m, :-s, :]
        elif s < 0:
            out[m, :s, :] = x[m, -s:, :]
        else:
            out[m] = x[m]
    return out


@torch.no_grad()
def embed_all(model, x, mean, std, batch=512):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = ((x[i : i + batch].float() - mean) / std).unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.embed(xb).float())
    emb = torch.cat(out)
    return emb / emb.norm(dim=1, keepdim=True).clamp_min(1e-8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", choices=["midterm", "full"], required=True)
    p.add_argument("--run", required=True, help="output dir, e.g. runs/clf_mid")
    p.add_argument("--test-cache", default="runs/cache/test")
    p.add_argument("--train-cache", default="runs/cache/train_cap100")
    p.add_argument("--dev-cache", default="", help="cache to draw dev clips from (default: train cache)")
    p.add_argument("--dev-frac", type=float, default=0.12)
    p.add_argument("--dev-cap", type=int, default=20)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--pitch-shift", type=int, default=0, help="max mel-bin shift (0 = off)")
    p.add_argument("--seed", type=int, default=1337, help="init/shuffle seed (also the split seed unless --split-seed)")
    p.add_argument("--split-seed", type=int, default=None, help="seed for the full-protocol dev holdout")
    p.add_argument("--width", type=int, default=1, help="channel multiplier (1 = 32/64/128/256)")
    p.add_argument("--max-train-instruments", type=int, default=0, help="random subset of train instruments (0 = all)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)

    splits = make_splits(args)
    x_tr, y_tr, _ = to_gpu(splits["train"], device)
    x_dev, y_dev, dev_meta = to_gpu(splits["dev"], device)
    n_classes = int(y_tr.max()) + 1
    # exact mean/std over all training values, in chunks to save GPU memory
    s1 = s2 = 0.0
    for i in range(0, len(x_tr), 4096):
        c = x_tr[i : i + 4096].double()
        s1, s2 = s1 + c.sum().item(), s2 + (c * c).sum().item()
    n = x_tr.numel()
    mean = s1 / n
    std = (s2 / n - mean * mean) ** 0.5
    sizes = {k: {"clips": len(v[2]), "instruments": len({v[1][r]["instrument"] for r in v[2]})} for k, v in splits.items()}
    print("sizes:", sizes, flush=True)
    (run / "config.json").write_text(json.dumps({**vars(args), "sizes": sizes, "mean": mean, "std": std}, indent=2))

    channels = tuple(c * args.width for c in (32, 64, 128, 256))
    model = CNN(n_classes, channels=channels, dropout=args.dropout).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = (len(x_tr) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.1
    )
    loss_fn = nn.CrossEntropyLoss()

    best, history = -1.0, []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        tot_loss, correct = 0.0, 0
        for i in range(0, len(x_tr), args.batch):
            idx = perm[i : i + args.batch]
            xb = pitch_shift(x_tr[idx].float(), args.pitch_shift)
            xb = ((xb - mean) / std).unsqueeze(1).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = loss_fn(logits.float(), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == y_tr[idx]).sum().item()
        dev_m = evaluate(embed_all(model, x_dev, mean, std), y_dev)
        row = {
            "epoch": epoch,
            "train_loss": tot_loss / len(x_tr),
            "train_acc": correct / len(x_tr),
            **{f"dev_{k}": v for k, v in dev_m.items() if k != "queries"},
            "elapsed_s": round(time.time() - t_start, 1),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if dev_m["mAP"] > best:
            best = dev_m["mAP"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "n_classes": n_classes}, run / "best.pt")
        (run / "history.json").write_text(json.dumps(history, indent=1))

    # final: best-by-dev checkpoint, scored once on the held-out test instruments
    ckpt = torch.load(run / "best.pt")
    model.load_state_dict(ckpt["model"])
    x_te, y_te, te_meta = to_gpu(splits["test"], device)
    emb = embed_all(model, x_te, mean, std)
    test_m = evaluate(emb, y_te)
    torch.save({"emb": emb.cpu(), "meta": te_meta}, run / "test_embeddings.pt")
    dev_emb = embed_all(model, x_dev, mean, std)
    torch.save({"emb": dev_emb.cpu(), "meta": dev_meta}, run / "dev_embeddings.pt")
    result = {"best_epoch": ckpt["epoch"], "best_dev_mAP": best, "test": test_m, "sizes": sizes,
              "train_minutes": round((time.time() - t_start) / 60, 2)}
    (run / "metrics.json").write_text(json.dumps(result, indent=2))
    print("FINAL", json.dumps(result))


if __name__ == "__main__":
    main()
