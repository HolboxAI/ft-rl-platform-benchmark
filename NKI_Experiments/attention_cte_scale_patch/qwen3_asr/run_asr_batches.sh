#!/usr/bin/env bash
# Same runs as run_asr_sweep.sh (one fresh process per kernel, length and repeat), scheduled to save time:
# all processes of a batch compile in parallel on separate groups of 4 NeuronCores, then they are
# released ONE AT A TIME to warm up and measure while the others sit idle.
# The two kernels of a pair use neighbouring core groups, swapped on every repeat.
# Run run_asr_sweep.sh with SMOKE=1 first: it builds ~/work/{before,after} and checks the checksums.
#
#   bash run_asr_batches.sh <model_dir> <batch: 1|2|3|ref> ...
set -uo pipefail
MODEL="${1:?model directory}"; shift
HERE="$(cd "$(dirname "$0")" && pwd)"
V=/opt/aws_neuronx_venv_torch_neuronx_2_14_0
WORK="$HOME/work"; RES="$HOME/asr_res"
K=src/nkilib_src/nkilib/core/attention/attention_cte.py
echo "f977211f0eda3c3aa1cf2468b2ded516d136bfb2353da44d1d575b9b57751398  $WORK/before/$K" | sha256sum -c - || exit 1
echo "49ece4c8705a7939edba2704d6905ba8bfa5a4bf2fa7d65f7f2806ec23cc9692  $WORK/after/$K" | sha256sum -c - || exit 1
LENS=(${LENS:-512 1024 1792 1920 2048 2176 4096})

start() { # <before|after> <label> <len> <nki|torch> <core group 0-15>
  ( export PATH="$V/bin:$PATH" VIRTUAL_ENV="$V" NEURON_RT_VISIBLE_CORES="$(($5 * 4))-$(($5 * 4 + 3))" \
      TMPDIR="$RES/tmp_$2" PYTHONPATH="$HOME/overlay_$1:$HOME/hf:$HERE" GATE="$RES/gate/$2" KERNEL="$4"
    mkdir -p "$TMPDIR"
    timeout 2400 python "$HERE/asr_ttft_tps.py" "$MODEL" "$HERE/inputs" "$3" "$RES/$2.json" > "$RES/$2.log" 2>&1
    echo $? > "$RES/gate/$2.exit"; rm -rf "$TMPDIR" ) &
}

for B in "$@"; do
  rm -rf "$RES/gate"; mkdir -p "$RES/gate"; ORDER=(); t0=$(date +%s)
  for j in "${!LENS[@]}"; do
    S=${LENS[$j]}
    if [ "$B" = ref ]; then
      start before "ref_$S" "$S" torch "$j"; ORDER+=("ref_$S")
    else
      if [ $((B % 2)) = 1 ]; then gb=$((2 * j)); ga=$((2 * j + 1)); O="before after"
      else gb=$((2 * j + 1)); ga=$((2 * j)); O="after before"; fi
      start before "before_${S}_r$B" "$S" nki "$gb"; start after "after_${S}_r$B" "$S" nki "$ga"
      for t in $O; do ORDER+=("${t}_${S}_r$B"); done
    fi
  done
  echo "$(date -u +%T) batch $B started ${#ORDER[@]} processes"
  # wait until every process has compiled or died
  while :; do
    n=0; for L in "${ORDER[@]}"; do [ -e "$RES/gate/$L.ready" ] || [ -e "$RES/gate/$L.exit" ] && n=$((n + 1)); done
    [ "$n" = "${#ORDER[@]}" ] && break
    sleep 5
  done
  echo "$(date -u +%T) batch $B compiled in $(($(date +%s) - t0)) s; measuring one at a time"
  for L in "${ORDER[@]}"; do
    touch "$RES/gate/$L.go"
    while [ ! -e "$RES/gate/$L.exit" ]; do sleep 2; done
    echo "$(date -u +%T) $L exit=$(cat "$RES/gate/$L.exit") $(grep -hE '^RESULT|Error' "$RES/$L.log" | head -1 | cut -c1-220)"
  done
  wait
  echo "BATCH_DONE $B"
done
echo ALL_BATCHES_DONE
