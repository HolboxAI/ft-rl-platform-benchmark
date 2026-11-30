"""Qwen3-ASR-0.6B as fixed-shape pure functions over the modules of the official qwen-asr 0.0.6 model.

Needs transformers 4.57.6. One graph per audio length: every shape is derived from Python ints.

Encoder attention is limited to windows of 104 tokens (about 8 s), as qwen-asr does with
FlashAttention-2 and native Transformers does on every backend. qwen-asr 0.0.6 on eager/sdpa
never applies its own window mask and attends over the whole recording instead.
The encoder never calls the patched kernel.
"""

import importlib.metadata
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000
HOP = 160           # samples per mel frame
CHUNK = 100         # mel frames per encoder chunk
NEW = 64            # extra KV cache slots, as in the earlier text-model TTFT test


def _import_backend():
    """Import qwen_asr.core.transformers_backend without qwen_asr/__init__.py, which pulls in
    demo and aligner dependencies (nagisa, soynlp, ...) that the model itself does not use."""
    if "qwen_asr" not in sys.modules:
        stub = types.ModuleType("qwen_asr")
        stub.__path__ = [str(importlib.metadata.distribution("qwen-asr").locate_file("qwen_asr"))]
        sys.modules["qwen_asr"] = stub
    from qwen_asr.core.transformers_backend import modeling_qwen3_asr, processing_qwen3_asr
    return modeling_qwen3_asr, processing_qwen3_asr


M, P = _import_backend()


def load_model(path, dtype, attn="sdpa"):
    model = M.Qwen3ASRForConditionalGeneration.from_pretrained(path, torch_dtype=dtype, attn_implementation=attn)
    return model.eval()


def load_processor(path):
    return P.Qwen3ASRProcessor.from_pretrained(path, fix_mistral_regex=True)


def prompt_text(processor):
    """The prompt qwen-asr builds for transcription with automatic language detection."""
    conv = [{"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
    return processor.apply_chat_template([conv], add_generation_prompt=True, tokenize=False)[0]


def prepare(processor, text, wav):
    """Host-side feature extraction: 16 kHz waveform -> token ids [1, L] and mel [128, T]."""
    x = processor(text=[text], audio=[wav], return_tensors="pt", padding=True)
    frames = int(x["feature_attention_mask"].sum())
    return x["input_ids"], x["input_features"][0, :, :frames].contiguous()


def _conv_len(n):
    for _ in range(3):
        n = (n - 1) // 2 + 1
    return n


def audio_tokens(frames):
    last = frames % CHUNK
    return (_conv_len(last) if last else 0) + (frames // CHUNK) * 13


def audio_span(ids, audio_token_id):
    pos = (ids[0] == audio_token_id).nonzero().flatten()
    start, n = int(pos[0]), int(pos.numel())
    assert int(pos[-1]) == start + n - 1, "audio placeholders must be contiguous"
    return start, n


def encoder(tower, mel):
    """mel [128, T] -> audio embeddings [N, output_dim]."""
    frames = mel.shape[1]
    chunks = (frames + CHUNK - 1) // CHUNK
    width = min(frames, CHUNK)                      # all chunks are padded to the longest one
    x = F.pad(mel, (0, chunks * width - frames))
    x = x.reshape(mel.shape[0], chunks, width).permute(1, 0, 2).unsqueeze(1)
    x = F.gelu(tower.conv2d1(x))
    x = F.gelu(tower.conv2d2(x))
    x = F.gelu(tower.conv2d3(x))
    b, c, f, t = x.shape
    x = tower.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
    x = x + tower.positional_embedding.positional_embedding[:t, :].unsqueeze(0).to(x.dtype)
    # Only the last chunk can be short, so the valid positions are the first N of the flat sequence.
    total = audio_tokens(frames)
    h = x.reshape(b * t, -1)[:total]
    window = t * (tower.n_window_infer // (tower.n_window * 2))
    bounds = [(s, min(s + window, total)) for s in range(0, total, window)]

    for layer in tower.layers:
        a = layer.self_attn
        y = layer.self_attn_layer_norm(h)
        q, k, v = (p(y).reshape(total, a.num_heads, -1).transpose(0, 1) for p in (a.q_proj, a.k_proj, a.v_proj))
        outs = []
        for s, e in bounds:
            w = torch.matmul(q[:, s:e], k[:, s:e].transpose(-1, -2)) * a.scaling
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
            outs.append(torch.matmul(w, v[:, s:e]))
        o = torch.cat(outs, 1).transpose(0, 1).reshape(total, -1)
        h = h + a.out_proj(o)
        h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))

    h = tower.ln_post(h)
    return tower.proj2(tower.act(tower.proj1(h)))


def torch_attention(q, k, v, mask, scale):
    """Same as torch_attention in device/e2e_ttft_tps.py."""
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    s = s.masked_fill(~mask, float("-inf"))
    return torch.matmul(s.softmax(-1), v.float()).to(q.dtype)


def embed_with_audio(thinker, ids, audio, start):
    """Text embeddings with the audio embeddings in place of the audio placeholder tokens."""
    emb = thinker.model.embed_tokens
    n = audio.shape[0]
    return torch.cat([emb(ids[:, :start]), audio.unsqueeze(0).to(emb.weight.dtype), emb(ids[:, start + n:])], 1)


def decoder_prefill(thinker, x, position_ids, attend):
    """attend(q [B,H,L,D], k [B,KV,L,D], v) -> (out [B,H,L,D], cache). Returns last-token logits."""
    body = thinker.model
    pos3 = position_ids.unsqueeze(0).expand(3, 1, -1)   # audio-only input: all three RoPE axes equal
    cos, sin = body.rotary_emb(x, pos3)
    caches = []
    for layer in body.layers:
        a = layer.self_attn
        h = layer.input_layernorm(x)
        B, L = h.shape[0], h.shape[1]
        d = a.head_dim
        q = a.q_norm(a.q_proj(h).view(B, L, -1, d)).transpose(1, 2)
        k = a.k_norm(a.k_proj(h).view(B, L, -1, d)).transpose(1, 2)
        v = a.v_proj(h).view(B, L, -1, d).transpose(1, 2)
        q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
        out, cache = attend(q.contiguous(), k.contiguous(), v.contiguous())
        caches.append(cache)
        x = x + a.o_proj(out.transpose(1, 2).reshape(B, L, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    logits = thinker.lm_head(body.norm(x)[:, -1]).float()
    return logits, caches


def load_wav(path):
    return np.load(path).astype(np.float32)
