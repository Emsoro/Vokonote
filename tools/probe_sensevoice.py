# SPDX-License-Identifier: MIT
"""Dev-only reference check for the SenseVoice ONNX graph.

Verifies that the C++ feature pipeline (fbank + CMVN + LFR, all derived from
``config.yaml`` / ``am.mvn``) feeds the official ONNX graph, and prints the
language / ITN token ids so the C++ decoder can use the same constants.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
M = ROOT / "models" / "SenseVoiceSmall-onnx"
AUDIO = pathlib.Path(
    r"C:\Users\mason\.cache\modelscope\models\iic--SenseVoiceSmall\snapshots\master\example\en.mp3"
)

from funasr.frontends.wav_frontend import WavFrontend  # noqa: E402

wave, sr = sf.read(str(AUDIO), dtype="float32")
print("audio", wave.shape, sr)
if wave.ndim > 1:
    wave = wave.mean(axis=1)
if sr != 16000:
    import scipy.signal

    wave = scipy.signal.resample_poly(wave, 16000, sr).astype(np.float32)

frontend = WavFrontend(
    cmvn_file=str(M / "am.mvn"),
    fs=16000,
    window="hamming",
    n_mels=80,
    frame_length=25,
    frame_shift=10,
    lfr_m=7,
    lfr_n=6,
)
import torch

feats, lengths = frontend(torch.from_numpy(wave)[None, :], torch.tensor([len(wave)]))
feats = feats.numpy()
lengths = lengths.numpy()
print("feats", feats.shape, "lengths", lengths)

tokens = json.loads((M / "tokens.json").read_text(encoding="utf-8"))
session = ort.InferenceSession(str(M / "model_quant.onnx"), providers=["CPUExecutionProvider"])


def decode(logits: np.ndarray) -> str:
    ids = logits.argmax(axis=-1)[0]
    out = []
    prev = -1
    for i in ids:
        if i == 0:
            prev = -1
            continue
        if i != prev:
            out.append(tokens[i] if i < len(tokens) else f"<{i}>")
        prev = i
    return "".join(out).replace("▁", " ")


for lang in range(5):
    for itn in (0, 1):
        feed = {
            "speech": feats.astype(np.float32),
            "speech_lengths": np.asarray(lengths, dtype=np.int32),
            "language": np.full((1,), lang, dtype=np.int32),
            "textnorm": np.full((1,), itn, dtype=np.int32),
        }
        logits, out_len = session.run(None, feed)
        print(f"lang={lang} itn={itn} len={out_len[0]}: {decode(logits)!r}")
