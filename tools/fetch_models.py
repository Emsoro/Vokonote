#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download the three runtime model sets and generate the Moonshine vocab.

    python tools/fetch_models.py

Only needed on the build/dev machine. The shipped application is pure C++ and
reads the resulting files from ``models/`` at runtime; no Python is installed
or required on customer machines.
"""
from __future__ import annotations

import json
import os
import pathlib

# Moonshine lives on Hugging Face; use the mirror by default for CN users.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download as hf_snapshot_download  # noqa: E402
from modelscope import snapshot_download as ms_snapshot_download  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESOURCES = ROOT / "resources"

MOONSHINE_REPO = "Immortalizer/moonshine-streaming-medium-onnx"
MOONSHINE_PATTERNS = [
    "encoder_model_quantized.onnx",
    "decoder_model_merged_quantized.onnx",
    "tokenizer.json",
]

MS_JOBS = [
    (
        "manyeyes/silero-vad-onnx",
        "silero-vad-onnx",
        ["silero_vad.onnx"],
    ),
    (
        "Xenova/opus-mt-en-zh",
        "opus-mt-en-zh-onnx",
        [
            "onnx/encoder_model.onnx",
            "onnx/decoder_model_merged.onnx",
            "source.spm",
            "target.spm",
            "vocab.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "generation_config.json",
        ],
    ),
]


def write_moonshine_vocab(tokenizer_path: pathlib.Path, out_path: pathlib.Path) -> None:
    data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as stream:
        for token, ident in sorted(vocab.items(), key=lambda kv: kv[1]):
            stream.write(f"{ident}\t{token}\n")
    print(f"[vocab] {len(vocab)} tokens -> {out_path}", flush=True)


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)

    dest = MODELS / "MoonshineStreamingMedium"
    print(f"[fetch] {MOONSHINE_REPO} -> {dest}", flush=True)
    hf_snapshot_download(
        repo_id=MOONSHINE_REPO,
        local_dir=str(dest),
        allow_patterns=MOONSHINE_PATTERNS,
    )
    write_moonshine_vocab(dest / "tokenizer.json", RESOURCES / "moonshine_vocab.tsv")

    for repo, folder, patterns in MS_JOBS:
        ms_dest = MODELS / folder
        print(f"[fetch] {repo} -> {ms_dest}", flush=True)
        ms_snapshot_download(repo, local_dir=str(ms_dest), allow_patterns=patterns)

    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
