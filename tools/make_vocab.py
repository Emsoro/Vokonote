# SPDX-License-Identifier: MIT
"""Dev-only: flatten SentencePiece + HF vocab into runtime TSV files.

    python tools/make_vocab.py

MarianTokenizer uses SentencePiece for the *segmentation* but the `vocab.json`
Ids for the ONNX model. The generated TSV files therefore contain
``vocab_id <TAB> bpe_score <TAB> piece`` so the C++ runtime can do both:
score-ordered BPE merges and id lookup without any Python/SentencePiece.
"""

from __future__ import annotations

import json
import pathlib

import sentencepiece as spm

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "models" / "opus-mt-en-zh-onnx"


def main() -> int:
    vocab = json.loads((D / "vocab.json").read_text(encoding="utf-8"))
    for name in ("source.spm", "target.spm"):
        processor = spm.SentencePieceProcessor()
        processor.load(str(D / name))
        path = D / name.replace(".spm", "_vocab.tsv")
        missing = 0
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for i in range(processor.get_piece_size()):
                piece = processor.id_to_piece(i)
                ident = vocab.get(piece)
                if ident is None:
                    missing += 1
                    continue
                safe = piece.replace("\t", "\\t").replace("\n", "\\n")
                out.write(f"{ident}\t{processor.get_score(i):.9f}\t{safe}\n")
        print(path, "missing:", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
