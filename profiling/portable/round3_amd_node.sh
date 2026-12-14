#!/bin/bash
# Round 3, item 4, on an MI350X (or MI355X) in the rocm/vllm container, root, one GPU:  bash round3_amd_node.sh <tag>
# - 30 s GEMM then 30 s attention (sustain_clock.py) with the amdsmi power log on, for a second attention kernel:
#   `flash_attn`, ROCm's flash-attention package (Composable Kernel fmha), 5 processes; aiter's kernel (round 2's)
#   again in the same session, 3 processes; torch SDPA, 3 processes (on the rocm/vllm image of 2026-12-14 its non-causal
#   path dispatches to aiter's same assembly kernel, so it repeats aiter_fa: see runs/round3/<tag>_kernel_names.txt)
# - E5's minimal kernel chain (decode_floor_bench.py --only pdl, which skips PDL on ROCm), 3 fresh processes
# TunableOp is off here (round 2's sustained runs had it on, which changes the GEMM phase, not the attention phase).
set -u
TAG=${1:?tag}
cd "$(dirname "$0")"; O=runs/round3; mkdir -p $O
tr '\0' '\n' < /proc/1/environ | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' | grep -vE '^(PUBLIC_KEY|HOSTNAME|RUNPOD_[A-Z_]*KEY)=' \
  | sed "s/'/'\\\\''/g; s/^\([^=]*\)=\(.*\)$/export \1='\2'/" > ~/envrc
. ~/envrc
exec 9>/tmp/round3.lock; flock -n 9 || { echo "another copy is running"; exit 1; }
PY=python3
{ $PY -c "import torch;p=torch.cuda.get_device_properties(0);print(torch.__version__,torch.version.hip,p.name,p.gcnArchName)"
  $PY -c "import flash_attn,os;print('flash_attn',flash_attn.__version__,'triton backend env:',os.environ.get('FLASH_ATTENTION_TRITON_AMD_ENABLE'))" 2>&1 | tail -1
  $PY -c "import aiter;print('aiter',getattr(aiter,'__version__','?'))" 2>&1 | tail -1
  amd-smi static -g 0 2>/dev/null | grep -iE "market|product|max.*clk|power" | grep -viE "serial" | head
  $PY - <<'EOF'
import torch
from torch.profiler import profile, ProfilerActivity
import attn_peak_bench as A
B = A.make_backends()
q = torch.randn(2, 8192, 16, 128, dtype=torch.bfloat16, device="cuda")
for name in ("flash_attn", "aiter_fa", "torch_sdpa"):
    if name not in B: print(name, "missing"); continue
    B[name](q, q, q, False); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        B[name](q, q, q, False); torch.cuda.synchronize()
    print(name, "kernels:", sorted({e.name[:90] for e in p.events() if str(e.device_type).endswith("CUDA")}))
EOF
} > $O/${TAG}_stack.txt 2>&1
cat $O/${TAG}_stack.txt
$PY amd_power_log.py $O/clocks_${TAG}.csv 0.5 0 &
LOG=$!
for i in 1 2 3; do $PY decode_floor_bench.py --only pdl --out $O/${TAG}_E5_$i.json > $O/${TAG}_E5_$i.log 2>&1; done
for i in 1 2 3 4 5; do $PY sustain_clock.py --backend flash_attn --out $O/${TAG}_sustain_flash_attn_$i.json > $O/${TAG}_sustain_flash_attn_$i.log 2>&1; done
for i in 1 2 3; do $PY sustain_clock.py --backend aiter_fa --out $O/${TAG}_sustain_aiter_fa_$i.json > $O/${TAG}_sustain_aiter_fa_$i.log 2>&1; done
for i in 1 2 3; do $PY sustain_clock.py --backend torch_sdpa --out $O/${TAG}_sustain_torch_sdpa_$i.json > $O/${TAG}_sustain_torch_sdpa_$i.log 2>&1; done
kill $LOG; echo ROUND3_AMD_DONE
