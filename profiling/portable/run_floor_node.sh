#!/bin/bash
# Runs decode_floor_bench.py the way runs/ was produced. On the GPU node (Lambda, user ubuntu, sudo).
# usage: bash run_floor_node.sh <tag> [gpu_ids...]
#   one GPU  (bash run_floor_node.sh h100sxmB 0):         5 full sessions one after another
#   5 GPUs   (bash run_floor_node.sh b200 0 1 2 3 4):     5 full sessions in parallel, one per GPU
#   traces only (ONLY_NSYS=1 bash run_floor_node.sh b200 0): setup + nsys E4 traces
# Steps: pinned venv -> clock logger -> E1 at two locked SM clocks (5 processes each, first GPU)
#        -> 5 full sessions (E1-E5) at default clocks -> nsys traces of E4 in graph mode.
set -u
TAG=${1:-node}; shift || true
GPUS=${*:-0}
G0=${GPUS%% *}
TORCH=${TORCH:-2.15.0}          # runs/: node B and B200 ran 2.15.0+cu132; node A ran 2.14.1+cu130
cd "$(dirname "$0")"
mkdir -p runs

# CUDA apt repo, for nsys and (old drivers only) the forward-compat libcuda
. /etc/os-release
if [ ! -f /usr/share/keyrings/cuda-archive-keyring.gpg ]; then
  REPO=ubuntu${VERSION_ID/./}
  wget -q -O /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64/cuda-keyring_1.1-1_all.deb \
    && sudo dpkg -i /tmp/cuda-keyring.deb >/dev/null && sudo apt-get update -qq >/dev/null 2>&1
fi

[ -d venv ] || { python3 -m venv venv; ./venv/bin/pip -q install -U pip; ./venv/bin/pip -q install "torch==$TORCH" triton numpy; }
PY=./venv/bin/python

# A driver older than the wheel's CUDA (e.g. 570 under a cu13x wheel) needs forward compat.
if ! $PY -c "import torch; torch.cuda.init()" 2>/dev/null; then
  CU=$($PY -c "import torch; print(torch.version.cuda.replace('.', '-'))")
  sudo apt-get install -y -qq cuda-compat-$CU >/dev/null 2>&1
  export LD_LIBRARY_PATH=/usr/local/cuda-${CU/-/.}/compat:${LD_LIBRARY_PATH:-}
fi
$PY -c "import torch,triton;print('stack',torch.__version__,torch.version.cuda,triton.__version__)" | tee runs/${TAG}_stack.txt
nvidia-smi -q -d CLOCK,POWER > runs/${TAG}_nvsmi_q.txt
sudo nvidia-smi -pm 1 >/dev/null

# one clock logger for the whole run (all GPUs)
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -lms 200 > runs/clocks_${TAG}.csv &
LOG=$!

MAXSM=$(nvidia-smi -i $G0 --query-gpu=clocks.max.sm --format=csv,noheader,nounits)
LOW=$((MAXSM*45/100/15*15)); HIGH=$MAXSM

# ONLY_NSYS=1 skips E1 and the 5 sessions and only takes the nsys traces (B200 trace, 2026-12)
if [ -z "${ONLY_NSYS:-}" ]; then
# E1 at two locked SM clocks, same probe, 5 processes each
for F in $LOW $HIGH; do
  sudo nvidia-smi -i $G0 -lgc $F,$F
  for i in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$G0 $PY decode_floor_bench.py --only floor --out runs/${TAG}_E1_lock${F}_$i.json
  done
done
sudo nvidia-smi -i $G0 -rgc

# 5 full sessions at default clocks. Wait only on the bench PIDs: a bare `wait` would also wait
# for the clock logger and never return.
NG=$(echo $GPUS | wc -w)
if [ "$NG" -ge 5 ]; then
  PIDS=""; i=0
  for g in $GPUS; do
    i=$((i+1)); [ $i -gt 5 ] && break
    CUDA_VISIBLE_DEVICES=$g $PY decode_floor_bench.py --pdl --out runs/${TAG}_full_gpu${g}_$i.json > runs/${TAG}_full_gpu${g}_$i.log 2>&1 &
    PIDS="$PIDS $!"
  done
  wait $PIDS
else
  for i in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$G0 $PY decode_floor_bench.py --pdl --out runs/${TAG}_full_gpu${G0}_$i.json > runs/${TAG}_full_gpu${G0}_$i.log 2>&1
  done
fi
fi
kill $LOG

# nsys: E4 in graph mode with per-node tracing, then sqlite for summarize_floor_runs.py
NSYS=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)
if [ -z "$NSYS" ]; then
  sudo apt-get install -y -qq $(apt-cache search "^nsight-systems-20[0-9][0-9]" | awk '{print $1}' | sort -V | tail -1) >/dev/null 2>&1
  NSYS=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)
fi
if [ -n "$NSYS" ]; then
  for c in "1 1024 unfused" "1 1024 fused" "32 4096 fused" "1 1024 fused compiled"; do
    set -- $c
    o=runs/${TAG}_e4_b$1_kv$(($2/1024))k_$3${4:+_$4}
    CUDA_VISIBLE_DEVICES=$G0 $NSYS profile --cuda-graph-trace=node -o $o -f true $PY nsys_e4.py $c
    $NSYS export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null
  done
else
  echo "nsys not available: no traces"
fi
echo DONE
