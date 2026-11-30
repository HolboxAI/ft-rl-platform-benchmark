"""Transcribe whole LibriSpeech clips with the official qwen-asr model on CPU, with the encoder
window mask applied and without it (qwen-asr 0.0.6's eager/sdpa behaviour), and report word errors.

  python check_transcription.py <model_dir> <librispeech_dummy.parquet> <out.json>
"""

import io
import json
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

import asr_common as A

TARGET_SECONDS = 30      # whole clips are added until the recording is at least this long
RECORDINGS = 3           # non-overlapping recordings, taken in utterance-id order


def words(s):
    s = re.sub(r"[^a-z' ]", " ", s.lower())
    return [{"mr": "mister", "mrs": "missus"}.get(w, w) for w in s.split()]   # LibriSpeech spells titles out


def word_errors(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


model_dir, parquet, out = sys.argv[1:4]
torch.set_grad_enabled(False)
th = A.load_model(model_dir, torch.float32, attn="sdpa").thinker
tower = th.audio_tower
proc = A.load_processor(model_dir)
text = A.prompt_text(proc)
eos = json.load(open(model_dir + "/generation_config.json"))["eos_token_id"]
rows = sorted(pq.read_table(parquet).to_pylist(), key=lambda r: r["id"])

recordings, clips, refs = [], [], []
for r in rows:
    a, _ = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    clips.append(a)
    refs.append(r["text"])
    if sum(map(len, clips)) >= TARGET_SECONDS * A.SAMPLE_RATE:
        recordings.append((np.concatenate(clips), " ".join(refs)))
        clips, refs = [], []
        if len(recordings) == RECORDINGS:
            break


def add_mask(module, args, kwargs):
    kwargs["attention_mask"] = tower._prepare_attention_mask(args[0], args[1])
    return args, kwargs


results = []
for i, (wav, ref) in enumerate(recordings):
    ids, mel = A.prepare(proc, text, wav)
    for mode in ("windowed", "unmasked"):
        hooks = [l.register_forward_pre_hook(add_mask, with_kwargs=True) for l in tower.layers] if mode == "windowed" else []
        gen = th.generate(input_ids=ids, attention_mask=torch.ones_like(ids), input_features=mel.unsqueeze(0),
                          feature_attention_mask=torch.ones(1, mel.shape[1], dtype=torch.long),
                          max_new_tokens=200, do_sample=False,
                          eos_token_id=eos, pad_token_id=eos[0])    # the inner thinker does not carry these
        for h in hooks:
            h.remove()
        raw = proc.tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        hyp = raw.split("<asr_text>")[-1]
        r = {"recording": i, "seconds": round(len(wav) / A.SAMPLE_RATE, 1), "encoder": mode,
             "ref_words": len(words(ref)), "word_errors": word_errors(words(ref), words(hyp)),
             "new_tokens": int(gen.shape[1] - ids.shape[1]), "output": raw, "reference": ref}
        results.append(r)
        json.dump(results, open(out, "w"), indent=1)
        print({k: r[k] for k in ("recording", "seconds", "encoder", "ref_words", "word_errors", "new_tokens")}, flush=True)
for mode in ("windowed", "unmasked"):
    e = sum(r["word_errors"] for r in results if r["encoder"] == mode)
    n = sum(r["ref_words"] for r in results if r["encoder"] == mode)
    print(f"{mode}: {e}/{n} word errors = {100 * e / n:.1f}%")
