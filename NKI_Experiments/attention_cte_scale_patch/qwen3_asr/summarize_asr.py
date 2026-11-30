"""Summarise <results>/<before|after>_<len>_r<rep>.json into the same table as the earlier TPS run.

  python summarize_asr.py <results folder> [<stage 1 folder with cpu_ref_<len>.pt>]

TPS = prompt_len / TTFT (median over repeats of each run's median TTFT).
Writes prefill_tps_decoder.csv (directly comparable with results_device/e2e_tps_sweep/prefill_tps.csv),
prefill_tps_asr.csv (encoder + decoder) and, if torch is available, correctness.txt.
"""

import csv
import glob
import json
import os
import re
import statistics as st
import sys

B = sys.argv[1]
HEAD = ["prompt_len", "pairs", "before_ttft_ms", "after_ttft_ms", "before_prefill_tps", "after_prefill_tps",
        "tps_change_pct", "paired_tps_change_min_pct", "paired_tps_change_max_pct"]
runs = {}
for f in glob.glob(os.path.join(B, "*_r*.json")):
    m = re.match(r"(before|after)_(\d+)_r(\d+)\.json$", os.path.basename(f))
    if m:
        r = json.load(open(f))
        assert f"/work/{m[1]}/" in r["kernel_file"], (f, r["kernel_file"])
        runs.setdefault((int(m[2]), m[1]), {})[int(m[3])] = r
lens = sorted({k[0] for k in runs})

for metric, name in (("decoder_ttft_ms", "prefill_tps_decoder.csv"), ("asr_ttft_ms", "prefill_tps_asr.csv")):
    rows = []
    print(f"\n== {metric}  (+ means the patched kernel is faster)")
    for S in lens:
        b, a = runs.get((S, "before"), {}), runs.get((S, "after"), {})
        reps = sorted(set(a) & set(b))
        if not reps:
            continue
        tb = {i: st.median(b[i][metric]) for i in reps}
        ta = {i: st.median(a[i][metric]) for i in reps}
        mb, ma = st.median(tb.values()), st.median(ta.values())
        paired = [(tb[i] / ta[i] - 1) * 100 for i in reps]
        rows.append([S, len(reps), round(mb, 3), round(ma, 3), round(S / mb * 1e3), round(S / ma * 1e3),
                     round((mb / ma - 1) * 100, 2), round(min(paired), 2), round(max(paired), 2)])
        print("  ".join(str(x) for x in rows[-1]))
    with open(os.path.join(B, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEAD)
        w.writerows(rows)

print("\n== parts, ms (median; encoder and feature extraction do not use the patched kernel)")
for S in lens:
    allr = [r for t in ("before", "after") for r in runs.get((S, t), {}).values()]
    print(S, "audio_s %.1f" % allr[0]["audio_seconds"], *(
        "%s %.2f" % (k, st.median(st.median(r[k]) for r in allr)) for k in ("encoder_ms", "feature_ms")))

try:
    import torch
except ImportError:
    sys.exit(0)
lines = []
for f in sorted(glob.glob(os.path.join(B, "*_r*.json.pt"))):
    label = os.path.basename(f)[:-8]
    S = label.split("_")[1]
    refs = {"device_torch": os.path.join(B, f"ref_{S}.json.pt")}
    if len(sys.argv) > 2:
        refs["cpu_official"] = os.path.join(sys.argv[2], f"cpu_ref_{S}.pt")
    x = torch.load(f)
    for name, path in refs.items():
        if not os.path.exists(path):
            continue
        r = torch.load(path)
        y = r["prefill_logits"] if "prefill_logits" in r else r["logits"]
        first = r["tokens"][0] if "tokens" in r else r["first_token"]
        p = x["prefill_logits"]
        lines.append(f"{label} vs {name}: max_rel_diff {float((p - y).abs().max() / y.abs().max()):.4f} "
                     f"same_first_token {x['tokens'][0] == first} "
                     f"top10_overlap {len(set(p.topk(10).indices[0].tolist()) & set(y.topk(10).indices[0].tolist()))}")
# the encoder must give identical output whichever kernel is loaded
for S in lens:
    es = [torch.load(f)["audio_embeds"] for f in glob.glob(os.path.join(B, f"*_{S}_r*.json.pt"))]
    if es:
        lines.append(f"encoder output identical across all {len(es)} runs at {S}: {all(torch.equal(es[0], e) for e in es)}")
open(os.path.join(B, "correctness.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
