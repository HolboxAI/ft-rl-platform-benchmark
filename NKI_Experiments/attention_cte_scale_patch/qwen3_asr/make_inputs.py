"""Build one waveform per decoder prompt length from public LibriSpeech clips (laptop step).

  python make_inputs.py <model_dir> <librispeech_dummy.parquet> <out_dir>

Clips are concatenated in utterance-id order; each input is a prefix of that one recording,
trimmed so that the decoder prompt has exactly the target number of tokens.
"""

import hashlib
import io
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

import asr_common as A

TARGETS = [128, 256, 512, 1024, 1792, 1920, 2048, 2176, 4096]

model_dir, parquet, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
rows = sorted(pq.read_table(parquet).to_pylist(), key=lambda r: r["id"])
clips, texts, ends, total = [], [], [], 0
for r in rows:
    a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    assert sr == A.SAMPLE_RATE and a.ndim == 1
    clips.append(a)
    total += len(a)
    ends.append(total)
    texts.append(r["text"])
long_wav = np.concatenate(clips)

proc = A.load_processor(model_dir)
text = A.prompt_text(proc)
audio_id = proc.tokenizer.convert_tokens_to_ids(proc.audio_token)
# tokens in the prompt that are not audio embeddings
ids, mel = A.prepare(proc, text, long_wav[:A.SAMPLE_RATE])
overhead = ids.shape[1] - A.audio_span(ids, audio_id)[1]

manifest = {"source": "hf-internal-testing/librispeech_asr_dummy (clean/validation)", "prompt": text,
            "non_audio_tokens": overhead, "inputs": []}
for L in TARGETS:
    frames = next(t for t in range(1, len(long_wav) // A.HOP + 1) if A.audio_tokens(t) == L - overhead)
    frames = max(t for t in range(frames, frames + 9) if A.audio_tokens(t) == L - overhead)
    wav = long_wav[:frames * A.HOP]
    assert len(wav) == frames * A.HOP, "not enough audio"
    ids, mel = A.prepare(proc, text, wav)
    start, n = A.audio_span(ids, audio_id)
    assert ids.shape[1] == L and mel.shape[1] == frames and n == A.audio_tokens(frames), (L, ids.shape, mel.shape, n)
    path = os.path.join(out, f"audio_{L}.npy")
    np.save(path, wav)
    whole = sum(e <= len(wav) for e in ends)
    manifest["inputs"].append({"prompt_len": L, "audio_tokens": n, "audio_start": start, "mel_frames": frames,
                               "seconds": round(len(wav) / A.SAMPLE_RATE, 2), "whole_clips": whole,
                               "reference_text_of_whole_clips": " ".join(texts[:whole]),
                               "sha256": hashlib.sha256(wav.tobytes()).hexdigest()})
    print(f"L={L:5d} audio_tokens={n:5d} frames={frames:6d} seconds={len(wav) / A.SAMPLE_RATE:7.2f}")
json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
