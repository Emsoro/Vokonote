# SPDX-License-Identifier: MIT
"""Download the three runtime models from ModelScope (魔搭社区).

    python tools/fetch_models.py

Only needed on the build/dev machine. The shipped application is pure C++ and
reads the resulting files from ``models/`` at runtime; no Python is installed
or required on customer machines.
"""

from __future__ import annotations

import pathlib

from modelscope import snapshot_download

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

JOBS = [
    (
        "iic/SenseVoiceSmall-onnx",
        "SenseVoiceSmall-onnx",
        ["model_quant.onnx", "tokens.json", "am.mvn", "config.yaml", "configuration.json"],
    ),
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


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    for repo, folder, patterns in JOBS:
        dest = MODELS / folder
        print(f"[fetch] {repo} -> {dest}", flush=True)
        snapshot_download(repo, local_dir=str(dest), allow_patterns=patterns)
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
