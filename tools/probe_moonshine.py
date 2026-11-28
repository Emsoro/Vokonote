#!/usr/bin/env python3
"""Probe Moonshine-v2 streaming-medium int8 ONNX runtime (English ASR)."""
import sys
import numpy as np
import onnxruntime as ort
import soundfile as sf
from tokenizers import Tokenizer

D = "models/MoonshineStreamingMedium"
AUDIO = sys.argv[1] if len(sys.argv) > 1 else "models/test_output.wav"

audio, sr = sf.read(AUDIO, dtype="float32")
assert sr == 16000, sr
if audio.ndim > 1:
    audio = audio.mean(axis=1)
pad = (-len(audio)) % 80
audio = np.pad(audio, (0, pad))
audio = np.ascontiguousarray(audio, dtype=np.float32)[None, :]
mask = np.ones_like(audio, dtype=np.int64)

enc = ort.InferenceSession(f"{D}/encoder_model_quantized.onnx", providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(f"{D}/decoder_model_merged_quantized.onnx", providers=["CPUExecutionProvider"])
hs = enc.run(None, {"input_values": audio, "attention_mask": mask})[0]
print("encoder hidden:", hs.shape)

tok = Tokenizer.from_file(f"{D}/tokenizer.json")
ids_to_piece = {i: t for t, i in tok.get_vocab().items()}

feed = {
    "input_ids": np.array([[1]], dtype=np.int64),
    "encoder_hidden_states": hs,
    "use_cache_branch": np.array([False]),
}
for i in range(14):
    k = np.zeros((1, 10, 0, 64), dtype=np.float32)
    v = np.zeros((1, 10, 0, 64), dtype=np.float32)
    ek = np.zeros((1, 10, hs.shape[1], 64), dtype=np.float32)
    ev = np.zeros((1, 10, hs.shape[1], 64), dtype=np.float32)
    for layer in range(14):
        feed[f"past_key_values.{layer}.decoder.key"] = k
        feed[f"past_key_values.{layer}.decoder.value"] = v
        feed[f"past_key_values.{layer}.encoder.key"] = ek
        feed[f"past_key_values.{layer}.encoder.value"] = ev

out = dec.run(None, feed)
names = [o.name for o in dec.get_outputs()]
logits = out[0]
token = int(np.argmax(logits[0, 0]))
print("first token:", token, repr(ids_to_piece.get(token)))

generated = [token]
for step in range(128):
    cache = {
        name.replace("present.", "past_key_values."): value
        for name, value in zip(names, out)
        if name != "logits"
    }
    feed = {
        "input_ids": np.array([[token]], dtype=np.int64),
        "encoder_hidden_states": hs,
        "use_cache_branch": np.array([True]),
    }
    feed.update(cache)
    out = dec.run(None, feed)
    token = int(np.argmax(out[0][0, 0]))
    generated.append(token)
    print(step, token, repr(ids_to_piece.get(token)))
    if token == 2:
        break

pieces = [ids_to_piece.get(i, "") for i in generated]
text = "".join(pieces).replace("▁", " ")
print("TEXT:", text)
print("DECODED:", tok.decode(generated, skip_special_tokens=True))
