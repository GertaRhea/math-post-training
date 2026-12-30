"""Build local character-level splits from a user-supplied UTF-8 text."""
import argparse
import pickle
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data/shakespeare_char")
    args = parser.parse_args()
    text = args.source.read_text(encoding="utf-8-sig")
    chars = sorted(set(text))
    split = int(len(text) * .9)
    if not 2 <= len(chars) <= 65536 or len(text) - split <= 32:
        parser.error("Need 2–65536 distinct characters and a validation split longer than 32 characters.")
    stoi = {c: i for i, c in enumerate(chars)}
    tokens = np.fromiter((stoi[c] for c in text), dtype=np.uint16, count=len(text))
    args.output.mkdir(parents=True, exist_ok=False)
    tokens[:split].tofile(args.output / "train.bin")
    tokens[split:].tofile(args.output / "val.bin")
    with (args.output / "meta.pkl").open("xb") as stream:
        pickle.dump(dict(vocab_size=len(chars), stoi=stoi, itos=dict(enumerate(chars))), stream)
    print(f"Train {split}, validation {len(text)-split}, vocabulary {len(chars)}")


if __name__ == "__main__":
    main()
