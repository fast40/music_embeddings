"""Cache log-mel spectrograms (midterm settings) for a set of NSynth clips.

Writes <out>.npy (N, 80, 251) float16 and <out>.json (one dict per clip).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from music_embeddings.audio_corpus import load_mel


def select_notes(examples, cap, min_notes, seed):
    by_instrument = {}
    for note in sorted(examples):
        by_instrument.setdefault(examples[note]["instrument_str"], []).append(note)
    rng = random.Random(seed)
    chosen = []
    for instrument in sorted(by_instrument):
        notes = by_instrument[instrument]
        if len(notes) < min_notes:
            continue
        if cap and len(notes) > cap:
            notes = sorted(rng.sample(notes, cap))
        chosen.extend(notes)
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True, help="path prefix, e.g. runs/cache/test")
    parser.add_argument("--cap", type=int, default=0, help="max clips per instrument (0 = all)")
    parser.add_argument("--min-notes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    examples = json.loads((data_dir / "examples.json").read_text())
    notes = select_notes(examples, args.cap, args.min_notes, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mels = np.lib.format.open_memmap(
        out.with_suffix(".npy"), mode="w+", dtype=np.float16, shape=(len(notes), 80, 251)
    )
    index = []
    for i, note in enumerate(tqdm(notes, desc="mel")):
        mels[i] = load_mel(data_dir / "audio" / f"{note}.wav").numpy()
        meta = examples[note]
        index.append(
            {
                "note": note,
                "instrument": meta["instrument_str"],
                "family": meta["instrument_family_str"],
                "source": meta["instrument_source_str"],
                "pitch": meta["pitch"],
                "velocity": meta["velocity"],
            }
        )
    mels.flush()
    out.with_suffix(".json").write_text(json.dumps(index))
    n_inst = len({r["instrument"] for r in index})
    print(f"wrote {out}.npy: {len(notes)} clips, {n_inst} instruments")


if __name__ == "__main__":
    main()
