#!/bin/bash
# Round-2 AMD runs, ideally on an MI355X (1,400 W), else MI350X. rocm/vllm image, root, one GPU.
# Copy next to the existing scripts in profiling/portable/ and run:  bash amd_followup_node.sh <tag>
# 1) attention + GEMM with PyTorch TunableOp on (tuned hipBLASLt GEMM), 5 sessions
# 2) 30 s sustained GEMM + attention, 3 sessions (sustain_clock.py)
# 3) decode bandwidth: e2_long.py (pure read + cold GEMV sweep), 3 sessions
# 4) decode floor and Llama-1B step: decode_floor_bench.py floor/chain/llama (no PDL on AMD)
# Changes from the brief's draft: the power/clock log is amd_power_log.py (amdsmi library: socket power,
# energy counter, GFX and MEM clock, unix time) because `amd-smi metric --csv` gave power N/A; e2_long.py, gemv_shapes.py
# and decode_floor_bench.py size their cold rotation/flush past the 256 MiB Infinity Cache on ROCm.
# Over SSH the container's ENV is not inherited: source the image's environment first, e.g.
#   tr '\0' '\n' < /proc/1/environ | sed 's/^/export /;s/=\(.*\)/="\1"/' > ~/envrc; . ~/envrc
set -u
TAG=${1:?tag}
cd "$(dirname "$0")"; mkdir -p runs/followup2; O=runs/followup2
exec 9>/tmp/followup2.lock; flock -n 9 || { echo "another copy is running"; exit 1; }
PY=python3
{ $PY -c "import torch;p=torch.cuda.get_device_properties(0);print(torch.__version__,torch.version.hip,p.name,p.gcnArchName)"; amd-smi static -g 0 2>/dev/null | grep -iE "market|product|max.*clk|power" | grep -viE "serial" | head; } | tee $O/${TAG}_stack.txt
# power, energy counter and clocks every 0.5 s via the amdsmi library (amd-smi's CSV showed power N/A here)
$PY amd_power_log.py $O/clocks_${TAG}.csv 0.5 0 &
LOG=$!
export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 PYTORCH_TUNABLEOP_FILENAME=$O/${TAG}_tunableop.csv
$PY attn_peak_bench.py --note "tunableop warmup" --out $O/attn_${TAG}_warm.json > $O/attn_${TAG}_warm.log 2>&1   # fills the tuning table
export PYTORCH_TUNABLEOP_TUNING=0
for i in 1 2 3 4 5; do $PY attn_peak_bench.py --note "tunableop on" --out $O/attn_${TAG}_$i.json > $O/attn_${TAG}_$i.log 2>&1; done
for i in 1 2 3; do $PY sustain_clock.py --out $O/${TAG}_sustain_$i.json > $O/${TAG}_sustain_$i.log 2>&1; done
unset PYTORCH_TUNABLEOP_ENABLED PYTORCH_TUNABLEOP_TUNING
for i in 1 2 3; do $PY e2_long.py --out $O/${TAG}_e2long_$i.json > $O/${TAG}_e2long_$i.log 2>&1; done
for i in 1 2 3; do $PY gemv_shapes.py --out $O/${TAG}_gemvshapes_$i.json > $O/${TAG}_gemvshapes_$i.log 2>&1; done
for m in floor chain llama; do for i in 1 2 3; do $PY decode_floor_bench.py --only $m --out $O/${TAG}_${m}_$i.json > $O/${TAG}_${m}_$i.log 2>&1; done; done
kill $LOG; echo AMD_FOLLOWUP2_DONE
