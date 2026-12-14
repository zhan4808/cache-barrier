#!/bin/bash
# AMD side of attn_peak_bench.py, inside a rocm/pytorch:latest container (root), one GPU.
#   bash amd_attn_node.sh <tag>
# Backends: aiter (ROCm/aiter from git, JIT-built kernels; flash_attn_func uses the asm v3 / CK
# forward), torch SDPA (ROCm's own flash path). 5 sessions, clocks logged per row via amd-smi.
set -u
TAG=${1:-amd}
cd "$(dirname "$0")"; mkdir -p runs
PY=python3
IMG=${IMG:-$(cat /etc/rocm-image-tag 2>/dev/null || echo "rocm/vllm:latest")}   # set IMG to the image tag/digest you ran
ROCM=$(hipconfig --version 2>/dev/null || cat /opt/rocm/.info/version 2>/dev/null || echo unknown)
command -v git >/dev/null || { apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git >/dev/null 2>&1; }
export PIP_BREAK_SYSTEM_PACKAGES=1
if ! $PY -c "import aiter" 2>/dev/null; then
  [ -d aiter/.git ] || git clone -q --recursive https://github.com/ROCm/aiter
  ( cd aiter && $PY -m pip install -q -r requirements.txt 2>/dev/null; PREBUILD_KERNELS=0 $PY setup.py develop ) > runs/attn_${TAG}_aiter_build.log 2>&1
fi
AITER=$(git -C aiter rev-parse --short HEAD 2>/dev/null || $PY -c "import aiter,os;print(getattr(aiter,'__version__','preinstalled'))")
STACK=$($PY -c "import torch;print('torch',torch.__version__,'hip',torch.version.hip)")
ARCH=$($PY -c "import torch;p=torch.cuda.get_device_properties(0);print(p.name,'|',p.gcnArchName)")
{ echo "$STACK rocm $ROCM image $IMG aiter $AITER"; echo "$ARCH"; amd-smi static -g 0 2>/dev/null | grep -iE "market|product|sku|vbios|max.*clk|power" | head -20; } | tee runs/attn_${TAG}_stack.txt
# warm the aiter JIT once so the first session's numbers do not include kernel builds
$PY - <<'EOF' >> runs/attn_${TAG}_aiter_build.log 2>&1
import torch, aiter
for s in (512, 4096):
    q = torch.randn(4, s, 16, 128, dtype=torch.bfloat16, device="cuda"); k = torch.randn_like(q); v = torch.randn_like(q)
    for c in (False, True): aiter.flash_attn_func(q, k, v, causal=c)
torch.cuda.synchronize(); print("aiter warm ok")
EOF
for i in 1 2 3 4 5; do
  $PY attn_peak_bench.py --note "$IMG; rocm $ROCM; $STACK; aiter $AITER" \
      --out runs/attn_${TAG}_$i.json > runs/attn_${TAG}_$i.log 2>&1
done
for i in 1 2 3; do $PY sustain_clock.py --out runs/${TAG}_sustain_$i.json > runs/${TAG}_sustain_$i.log 2>&1; done
echo ATTN_DONE
