"""Stage 1 check on CPU: do the fixed-shape functions compute what the official model computes?

  python check_cpu.py <model_dir> <inputs_dir> <out.json> <len> [<len> ...]

Reference: the official qwen-asr forward (eager attention, float32). For the encoder, each layer is
given the window mask built by the package's own _prepare_attention_mask. The unmasked behaviour of
qwen-asr 0.0.6 on eager is also measured, to size the difference.
Static path: asr_common with plain torch attention in the decoder. No NKI kernel runs on CPU.
"""

import json
import os
import sys
import time

import torch

import asr_common as A

model_dir, inputs, out = sys.argv[1:4]
lens = [int(x) for x in sys.argv[4:]]
torch.set_grad_enabled(False)
model = A.load_model(model_dir, torch.float32, attn="eager")
th = model.thinker
tower = th.audio_tower
proc = A.load_processor(model_dir)
text = A.prompt_text(proc)
REP = th.config.text_config.num_attention_heads // th.config.text_config.num_key_value_heads


def official_features(mel, windowed):
    """th.get_audio_features, optionally with the package's window mask passed to every layer."""
    hooks = []
    if windowed:
        def add_mask(module, args, kwargs):
            hidden, cu = args[0], args[1]
            kwargs["attention_mask"] = tower._prepare_attention_mask(hidden, cu)
            return args, kwargs
        hooks = [l.register_forward_pre_hook(add_mask, with_kwargs=True) for l in tower.layers]
    try:
        T = mel.shape[1]
        return th.get_audio_features(mel.unsqueeze(0), feature_attention_mask=torch.ones(1, T, dtype=torch.long))
    finally:
        for h in hooks:
            h.remove()


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def attend(q, k, v):
    L = q.shape[2]
    mask = torch.ones(L, L, dtype=torch.bool).tril()
    return A.torch_attention(q, k.repeat_interleave(REP, 1), v.repeat_interleave(REP, 1), mask,
                             q.shape[-1] ** -0.5), None


audio_id = th.config.audio_token_id
results = json.load(open(out)) if os.path.exists(out) else {}
for L in lens:
    t0 = time.time()
    ids, mel = A.prepare(proc, text, A.load_wav(os.path.join(inputs, f"audio_{L}.npy")))
    start, n = A.audio_span(ids, audio_id)
    ref_audio = official_features(mel, windowed=True)
    mine_audio = A.encoder(tower, mel)
    unmasked = official_features(mel, windowed=False)

    ref = th(input_ids=ids, input_features=None, use_cache=False,
             inputs_embeds=A.embed_with_audio(th, ids, ref_audio, start)).logits[:, -1].float()
    # the official merge (masked_scatter) must give the same embeddings as the static concat
    emb = th.get_input_embeddings()(ids)
    scattered = emb.masked_scatter(th.get_placeholder_mask(ids, inputs_embeds=emb), ref_audio)
    merge_equal = bool(torch.equal(scattered, A.embed_with_audio(th, ids, ref_audio, start)))
    mine = A.decoder_prefill(th, A.embed_with_audio(th, ids, mine_audio, start),
                             torch.arange(ids.shape[1]).unsqueeze(0), attend)[0]
    r = {"prompt_len": L, "audio_tokens": n, "encoder_max_rel_diff": rel(mine_audio, ref_audio),
         "unmasked_encoder_max_rel_diff_from_windowed": rel(unmasked, ref_audio),
         "merge_equal": merge_equal, "logits_max_rel_diff": rel(mine, ref),
         "same_first_token": int(mine.argmax()) == int(ref.argmax()),
         "top10_overlap": len(set(mine.topk(10).indices[0].tolist()) & set(ref.topk(10).indices[0].tolist())),
         "first_token": proc.tokenizer.decode([int(ref.argmax())]), "seconds": round(time.time() - t0, 1)}
    results[str(L)] = r
    json.dump(results, open(out, "w"), indent=1)
    # clone(): ref is a view into the all-position logits, and torch.save would write the whole storage
    torch.save({"logits": ref.clone(), "first_token": int(ref.argmax())},
               os.path.join(os.path.dirname(out), f"cpu_ref_{L}.pt"))
    print(json.dumps(r), flush=True)
