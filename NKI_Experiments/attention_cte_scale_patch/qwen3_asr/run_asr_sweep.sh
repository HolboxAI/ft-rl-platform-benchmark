#!/usr/bin/env bash
# Qwen3-ASR prefill TTFT/TPS, original vs patched kernel, on the Trainium instance.
#
#   bash run_asr_sweep.sh <unpatched nki-library-main with the .patch at its root> <model_dir>
#
# Expects: this folder (with inputs/) next to nki_attn.py, and transformers==4.57.6 plus
# qwen-asr==0.0.6 (--no-deps) installed into ~/hf.
# SMOKE=1 only compiles and times one short and one long input once per kernel.
# Stops before measuring if the patch or either kernel differs from the earlier TPS run.
set -euo pipefail

REPO="${1:?path to nki-library-main}"; MODEL="${2:?model directory}"
HERE="$(cd "$(dirname "$0")" && pwd)"
V=/opt/aws_neuronx_venv_torch_neuronx_2_14_0
WORK="$HOME/work"; RES="$HOME/asr_res"; mkdir -p "$WORK" "$RES"
K=src/nkilib_src/nkilib/core/attention/attention_cte.py

PATCH_SHA=0c3a08e9b9b3d399b43e2adcd693681304a1e2e2e17b677cc60eae13fdb2bd8d
BEFORE_SHA=f977211f0eda3c3aa1cf2468b2ded516d136bfb2353da44d1d575b9b57751398
AFTER_SHA=49ece4c8705a7939edba2704d6905ba8bfa5a4bf2fa7d65f7f2806ec23cc9692

rm -rf "$WORK/before" "$WORK/after"
cp -r "$REPO" "$WORK/before"; cp -r "$REPO" "$WORK/after"
echo "$PATCH_SHA  $WORK/after/attention_cte_fp32_scale_in_exp.patch" | sha256sum -c -
(cd "$WORK/after" && git init -q && git apply attention_cte_fp32_scale_in_exp.patch)
echo "$BEFORE_SHA  $WORK/before/$K" | sha256sum -c -
echo "$AFTER_SHA  $WORK/after/$K" | sha256sum -c -
for t in before after; do
  mkdir -p "$HOME/overlay_$t"; ln -sfn "$WORK/$t/src/nkilib_src/nkilib" "$HOME/overlay_$t/nkilib"
done
{ date -u; uname -r; "$V/bin/pip" list 2>/dev/null | grep -iE "^(neuronx-cc|nki|numpy|torch|torch-neuronx) "
  PYTHONPATH="$HOME/hf" "$V/bin/python" -c "import transformers;print('transformers',transformers.__version__)"
  sha256sum "$WORK/before/$K" "$WORK/after/$K" "$MODEL/model.safetensors"; } > "$RES/environment.txt"

one() { # <before|after> <label> <len> <nki|torch>
  ( export PATH="$V/bin:$PATH" VIRTUAL_ENV="$V" NEURON_RT_VISIBLE_CORES=0-3 TMPDIR="$RES/tmp_$2" \
      PYTHONPATH="$HOME/overlay_$1:$HOME/hf:$HERE"
    mkdir -p "$TMPDIR"
    KERNEL="$4" timeout 1800 python "$HERE/asr_ttft_tps.py" "$MODEL" "$HERE/inputs" "$3" "$RES/$2.json" > "$RES/$2.log" 2>&1 || true
    rm -rf "$TMPDIR" )
  echo "$(date -u +%T) $2 $(grep -hE '^RESULT|Error' "$RES/$2.log" | head -1 | cut -c1-220)"
}

if [ "${SMOKE:-0}" = 1 ]; then
  for S in 256 4096; do for t in before after; do one "$t" "smoke_${t}_$S" "$S" nki; done; done
  echo SMOKE_COMPLETE; exit 0
fi

LENS="${LENS:-2048 1792 2176 1920 1024 4096 512 256 128}"
for S in $LENS; do one before "ref_$S" "$S" torch; done
echo REF_DONE
# Which kernel goes first swaps on every repeat.
for r in 1 2 3; do
  for S in $LENS; do
    if [ $((r % 2)) = 1 ]; then O="before after"; else O="after before"; fi
    for t in $O; do one "$t" "${t}_${S}_r$r" "$S" nki; done
  done
  echo "ROUND_DONE $r"
done
echo SWEEP_COMPLETE
