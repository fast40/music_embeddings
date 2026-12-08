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
    corpus = workdir / "bible_clean.txt"
    out = workdir / "embeddings.pt"
    if not corpus.exists():
        raise SystemExit(f"missing corpus: {corpus} (run audio_corpus first)")

    env = os.environ.copy()
    env["WORD2VEC_CORPUS"] = str(corpus)
    env["WORD2VEC_OUT"] = str(out)
    engine = REPO_ROOT / "word2vec" / "word2vec.py"
    # The original checkout can have this legacy directory moved locally.
    if not engine.is_file():
        engine = REPO_ROOT / "music-embeddings" / "word2vec.py"
    cmd = [sys.executable, str(engine)]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
    print("wrote:", out, "and", str(out) + ".stoi")


if __name__ == "__main__":
    main()
