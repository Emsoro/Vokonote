#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate id->token TSV for Moonshine BPE decoding from tokenizer.json.

Usage:
  python tools/make_moonshine_vocab.py models/MoonshineStreamingMedium/tokenizer.json resources/moonshine_vocab.tsv

The TSV is plain UTF-8: one "id<TAB>token" per line. The C++ runtime only needs
the reverse map (id -> piece) to decode decoder output ids; BPE merges are not
needed because we never encode text at runtime.
"""
import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    data = json.loads(src.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="\n") as f:
        for token, ident in sorted(vocab.items(), key=lambda kv: kv[1]):
            f.write(f"{ident}\t{token}\n")
    print(f"wrote {len(vocab)} tokens to {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
