import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", default="runs/audio_words")
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    corpus = workdir / "audio_tokens.txt"
    if not corpus.is_file():
        corpus = workdir / "bible_clean.txt"  # Mid-point run directories used this name.
    out = workdir / "embeddings.pt"
    if not corpus.exists():
        raise SystemExit(f"missing corpus: {corpus} (run audio_corpus first)")

    env = os.environ.copy()
    env["WORD2VEC_CORPUS"] = str(corpus)
    env["WORD2VEC_OUT"] = str(out)
    cmd = [sys.executable, str(REPO_ROOT / "word2vec" / "word2vec.py")]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
    print("wrote:", out, "and", str(out) + ".stoi")


if __name__ == "__main__":
    main()
