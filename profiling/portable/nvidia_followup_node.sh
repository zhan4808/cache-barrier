#!/bin/bash
# Round-2 follow-up runs on one NVIDIA node (B200 or H100 SXM). Copy into profiling/portable/ and run there.
#   bash nvidia_followup_node.sh <tag> [b200|h100]
# 1) E5 (PDL) alone in fresh processes, then E4 alone, so neither inherits the other's state
# 2) B200 only: 30 s sustained attention with cuDNN (torch_sdpa) and FA4, both at default clocks
# 3) Llama-1B GEMV shapes, cold, long window (gemv_shapes.py), and attention at locked top clock
# 4) gpt-oss-20b v2 sweep (gptoss_vllm_bench_v2.sh)
# Changes from the brief's draft: sudo for the clock lock when not root, and the lock attempt's
# outcome is written to runs/followup2/<tag>_clock_lock.txt either way.
set -u
TAG=${1:?tag}; ROLE=${2:-b200}
cd "$(dirname "$0")"; mkdir -p runs/followup2
exec 9>/tmp/followup2.lock; flock -n 9 || { echo "another copy is running, refusing to start"; exit 1; }
nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -q . && { echo "GPU not idle:"; nvidia-smi; exit 1; }
PY=${PY:-./venv/bin/python}; [ -x "$PY" ] || PY=python3
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -lms 500 > runs/followup2/clocks_${TAG}.csv &
LOG=$!
$PY -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))" | tee runs/followup2/${TAG}_stack.txt
for i in 1 2 3; do $PY decode_floor_bench.py --only pdl --pdl --out runs/followup2/${TAG}_E5_fresh_$i.json > runs/followup2/${TAG}_E5_fresh_$i.log 2>&1; done
for i in 1 2 3; do $PY decode_floor_bench.py --only llama --out runs/followup2/${TAG}_E4_fresh_$i.json > runs/followup2/${TAG}_E4_fresh_$i.log 2>&1; done
if [ "$ROLE" = b200 ]; then
  for b in torch_sdpa fa4_cute; do for i in 1 2 3; do
    $PY sustain_clock.py --backend $b --out runs/followup2/${TAG}_sustain_${b}_$i.json > runs/followup2/${TAG}_sustain_${b}_$i.log 2>&1
  done; done
fi
for i in 1 2 3; do $PY gemv_shapes.py --out runs/followup2/${TAG}_gemvshapes_$i.json > runs/followup2/${TAG}_gemvshapes_$i.log 2>&1; done
# attention at locked top clock (needs root on a VM); skipped if the clock can't be locked
MAXC=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1)
if $SUDO nvidia-smi -lgc $MAXC,$MAXC > runs/followup2/${TAG}_clock_lock.txt 2>&1; then
  for i in 1 2 3; do $PY attn_peak_bench.py --note "locked $MAXC MHz" --out runs/followup2/attn_${TAG}_locked_$i.json > runs/followup2/attn_${TAG}_locked_$i.log 2>&1; done
  $SUDO nvidia-smi -rgc >/dev/null 2>&1
else
  echo "clock lock failed; locked-clock attention skipped" >> runs/followup2/${TAG}_clock_lock.txt
fi
kill $LOG
bash gptoss_vllm_bench_v2.sh ${TAG}
echo FOLLOWUP2_DONE
