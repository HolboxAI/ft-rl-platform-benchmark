"""Compare the saved Trainium score files with the official CPU reference. Paths are those of the test instance;
it runs in that Python environment on CPU. Prints one JSON object per line."""
import glob, hashlib, json, os, sys, time
sys.path[:0] = ["/home/ubuntu/hf", "/home/ubuntu/in/asr"]
import torch

RES = "/home/ubuntu/asr_res"
CPU = "/home/ubuntu/in/asr/results_stage1"
LENS = [512, 1024, 1792, 1920, 2048, 2176, 4096]
torch.set_grad_enabled(False)


def emit(kind, **kw):
    print(json.dumps(dict(k=kind, **kw), separators=(",", ":")), flush=True)


def load(p):
    return torch.load(p, map_location="cpu")


def cmp(x, y):
    """x: logits under test, y: reference logits, both [1, vocab]."""
    x, y = x.float(), y.float()
    ref_top = int(y.argmax())
    fin = bool(torch.isfinite(x).all())
    return dict(rel=round(float((x - y).abs().max() / y.abs().max()), 4), same=int(x.argmax()) == ref_top,
                top10=len(set(x.topk(10).indices[0].tolist()) & set(y.topk(10).indices[0].tolist())),
                ref_rank=int((x[0] > x[0, ref_top]).sum()) + 1, tok=int(x.argmax()), finite=fin)


emit("files", ref=sorted(os.path.basename(p) for p in glob.glob(RES + "/ref_*")),
     timed_pt=len(glob.glob(RES + "/before_*_r*.json.pt")) + len(glob.glob(RES + "/after_*_r*.json.pt")))
emb = {}
for L in LENS:
    cpu = load(f"{CPU}/cpu_ref_{L}.pt")["logits"]
    paths = {}
    if os.path.exists(f"{RES}/ref_{L}.json.pt"):
        paths["devtorch"] = [f"{RES}/ref_{L}.json.pt"]
    for t in ("before", "after"):
        paths[t] = sorted(glob.glob(f"{RES}/{t}_{L}_r*.json.pt"))
    first = {}
    for name, ps in paths.items():
        if not ps:
            continue
        ds = [load(p) for p in ps]
        first[name] = ds[0]
        emit("vs_cpu", L=L, run=name, n=len(ds),
             reps_identical=all(torch.equal(ds[0]["prefill_logits"], d["prefill_logits"]) for d in ds),
             **cmp(ds[0]["prefill_logits"], cpu))
        emb.setdefault(L, {})[name] = [d["audio_embeds"] for d in ds]
    if "before" in first and "after" in first:
        emit("after_vs_before", L=L, **cmp(first["after"]["prefill_logits"], first["before"]["prefill_logits"]))
    for t in ("before", "after"):
        if t in first and "devtorch" in first:
            emit("vs_devtorch", L=L, run=t, **cmp(first[t]["prefill_logits"], first["devtorch"]["prefill_logits"]))
    all_e = [e for es in emb.get(L, {}).values() for e in es]
    emit("encoder_runs", L=L, runs=len(all_e), identical=all(torch.equal(all_e[0], e) for e in all_e))
emit("phase", done=1)

import asr_common as A
th = A.load_model("/home/ubuntu/model", torch.float32).thinker
proc = A.load_processor("/home/ubuntu/model")
text = A.prompt_text(proc)
cpu_audio = {}
for L in LENS:
    ids, mel = A.prepare(proc, text, A.load_wav(f"/home/ubuntu/in/asr/inputs/audio_{L}.npy"))
    e = A.encoder(th.audio_tower, mel.float())
    cpu_audio[L] = (ids, e)
    d = emb[L]["before"][0].float()
    emit("encoder_vs_cpu", L=L, rel=round(float((d - e).abs().max() / e.abs().max()), 4),
         mean_abs_rel=round(float((d - e).abs().mean() / e.abs().mean()), 5), finite=bool(torch.isfinite(d).all()))
emit("phase", done=2)

REP = th.config.text_config.num_attention_heads // th.config.text_config.num_key_value_heads


def attend(q, k, v):
    L = q.shape[2]
    mask = torch.ones(L, L, dtype=torch.bool).tril()
    return A.torch_attention(q, k.repeat_interleave(REP, 1), v.repeat_interleave(REP, 1), mask, q.shape[-1] ** -0.5), None


# CPU decoder fed with the encoder output saved by the old-kernel Trainium run
for L in (2048, 2176, 1920):
    t0 = time.time()
    ids, _ = cpu_audio[L]
    start, _n = A.audio_span(ids, th.config.audio_token_id)
    x = A.embed_with_audio(th, ids, emb[L]["before"][0].float(), start)
    logits = A.decoder_prefill(th, x, torch.arange(ids.shape[1]).unsqueeze(0), attend)[0]
    emit("cpu_decoder_on_device_audio", L=L, secs=round(time.time() - t0),
         **cmp(logits, load(f"{CPU}/cpu_ref_{L}.pt")["logits"]))
emit("phase", done=3)
