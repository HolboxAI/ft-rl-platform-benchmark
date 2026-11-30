"""Prefill TTFT and TPS for Qwen3-ASR-0.6B, one request at a time. Same method as device/e2e_ttft_tps.py.

Decoder attention in all layers calls whichever nkilib `attention_cte` is first on PYTHONPATH
(original or patched), through device/nki_attn.py. The audio encoder is plain torch ops and is the
same for both. KERNEL=torch replaces the kernel call with plain torch attention (reference).
Decode is not run: it would not use the patched kernel.

  python asr_ttft_tps.py <model_dir> <inputs_dir> <prompt_len> <out.json>

Timings (host to host, median over N warm requests):
  decoder_ttft_ms  token ids on host -> first token on host (audio embeddings already on device);
                   the same definition as the earlier text-model test
  asr_ttft_ms      mel features and token ids on host -> first token on host (encoder + decoder)
  encoder_ms       mel features on host -> encoder finished (one value copied back to confirm)
  feature_ms       waveform -> mel features and token ids, on the host CPU
BACKEND=eager DEVICE=cpu KERNEL=torch N=1 runs the same script on a laptop as a dry run.
"""

import json
import os
import sys
import time

import torch

import asr_common as A

model_dir, inputs, S, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
USE_NKI = os.environ.get("KERNEL", "nki") == "nki"
BACKEND = os.environ.get("BACKEND", "neuron")
DEVICE = os.environ.get("DEVICE", "neuron")
N = int(os.environ.get("N", "20"))
WARMUP = 3
if USE_NKI:
    import nki_attn
    import nkilib.core.attention.attention_cte as km

torch.set_grad_enabled(False)
thinker = A.load_model(model_dir, torch.bfloat16).thinker.to(DEVICE)
tower = thinker.audio_tower
tcfg = thinker.config.text_config
SCALE = tcfg.head_dim ** -0.5
REP = tcfg.num_attention_heads // tcfg.num_key_value_heads

proc = A.load_processor(model_dir)
text = A.prompt_text(proc)
wav = A.load_wav(os.path.join(inputs, f"audio_{S}.npy"))
ids_cpu, mel_cpu = A.prepare(proc, text, wav)
mel_cpu = mel_cpu.to(torch.bfloat16)
assert ids_cpu.shape[1] == S, ids_cpu.shape
START, N_AUDIO = A.audio_span(ids_cpu, thinker.config.audio_token_id)


def encode_fn(mel):
    return A.encoder(tower, mel)


def prefill_fn(ids, audio, position_ids, pad):
    def attend(q, k, v):
        if USE_NKI:
            out = nki_attn.attn(q, k, v, SCALE)
        else:
            L = q.shape[2]
            mask = torch.ones(L, L, dtype=torch.bool, device=q.device).tril()
            out = A.torch_attention(q, k.repeat_interleave(REP, 1), v.repeat_interleave(REP, 1), mask, SCALE)
        return out, (torch.cat([k, pad], 2), torch.cat([v, pad], 2))
    logits, caches = A.decoder_prefill(thinker, A.embed_with_audio(thinker, ids, audio, START), position_ids, attend)
    return logits, logits.argmax(-1, keepdim=True), caches


encode = torch.compile(encode_fn, backend=BACKEND, fullgraph=True)
prefill = torch.compile(prefill_fn, backend=BACKEND, fullgraph=True)
pad = torch.zeros(1, tcfg.num_key_value_heads, A.NEW, tcfg.head_dim, dtype=torch.bfloat16).to(DEVICE)
position_ids = torch.arange(S).unsqueeze(0).to(DEVICE)


def run_asr():
    t = time.perf_counter()
    audio = encode(mel_cpu.to(DEVICE))
    logits, tok, _ = prefill(ids_cpu.to(DEVICE), audio, position_ids, pad)
    first = int(tok.cpu())
    return (time.perf_counter() - t) * 1e3, audio, logits, first


def run_decoder(audio):
    t = time.perf_counter()
    _, tok, _ = prefill(ids_cpu.to(DEVICE), audio, position_ids, pad)
    int(tok.cpu())
    return (time.perf_counter() - t) * 1e3


def run_encoder():
    t = time.perf_counter()
    encode(mel_cpu.to(DEVICE))[0, 0].item()
    return (time.perf_counter() - t) * 1e3


t_compile = time.time()
_, audio, logits, first = run_asr()                      # compiles both graphs
compile_s = time.time() - t_compile
GATE = os.environ.get("GATE")
if GATE:                                                 # compiled in parallel; measure only when told to
    open(GATE + ".ready", "w").close()
    while not os.path.exists(GATE + ".go"):
        time.sleep(1)
feature_ms = []
for _ in range(min(N, 5)):
    t = time.perf_counter()
    A.prepare(proc, text, wav)
    feature_ms.append((time.perf_counter() - t) * 1e3)
for _ in range(WARMUP if N > 1 else 0):
    run_asr()
    run_decoder(audio)
    run_encoder()
decoder_ms = [run_decoder(audio) for _ in range(N)]
asr_ms = [run_asr()[0] for _ in range(N)]
encoder_ms = [run_encoder() for _ in range(N)]

torch.save({"prefill_logits": logits.cpu(), "audio_embeds": audio.cpu(), "tokens": [first]}, OUT + ".pt")
res = {"model": "Qwen/Qwen3-ASR-0.6B", "prompt_len": S, "audio_tokens": N_AUDIO,
       "audio_seconds": len(wav) / A.SAMPLE_RATE, "kernel": os.environ.get("KERNEL", "nki"),
       "kernel_file": os.path.realpath(km.__file__) if USE_NKI else None,
       "logical_neuron_cores": nki_attn.LNC if USE_NKI else None, "first_token": first,
       "first_token_text": proc.tokenizer.decode([first]), "compile_s": compile_s,
       "neuron_cores": os.environ.get("NEURON_RT_VISIBLE_CORES"), "gated": bool(GATE),
       "decoder_ttft_ms": decoder_ms, "asr_ttft_ms": asr_ms, "encoder_ms": encoder_ms, "feature_ms": feature_ms}
json.dump(res, open(OUT, "w"))
med = lambda a: sorted(a)[len(a) // 2]
print("RESULT", S, res["kernel"], "compile_s %.0f decoder_ttft_ms %.2f asr_ttft_ms %.2f encoder_ms %.2f feature_ms %.1f" %
      (compile_s, med(decoder_ms), med(asr_ms), med(encoder_ms), med(feature_ms)))
