#!/bin/bash
# Round-2 setup on a RunPod vllm/vllm-openai:latest container (root), then nvidia_followup_node.sh.
#   SPEC_MODEL=<eagle3 head> bash followup2_runpod_setup.sh <tag> <b200|h100>
# - bench venv (avenv) with the newest torch + triton + flash-attn-4, as in round 1; vLLM stays the image's
# - <tag>_stack_extra.txt: driver, both stacks, and which kernels torch SDPA dispatches to on this GPU
# - KERNSUM_DIR=<dir of .nsys-rep>: install nsys and write the top-20 cuda_gpu_kern_sum CSV per report first
set -u
TAG=${1:?tag}; ROLE=${2:?b200|h100}
cd "$(dirname "$0")"; mkdir -p runs/followup2
# SSH sessions do not inherit the image's ENV
tr '\0' '\n' < /proc/1/environ | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' | grep -vE '^(PUBLIC_KEY|HOSTNAME|RUNPOD_[A-Z_]*KEY)=' \
  | sed "s/'/'\\\\''/g; s/^\([^=]*\)=\(.*\)$/export \1='\2'/" > ~/envrc
. ~/envrc
command -v flock >/dev/null || { apt-get update -qq; apt-get install -y -qq util-linux >/dev/null; }
if [ ! -x avenv/bin/python ]; then
  if command -v uv >/dev/null; then
    uv venv -q avenv --python 3.12 && VIRTUAL_ENV=$PWD/avenv uv pip install -q torch triton numpy \
      && VIRTUAL_ENV=$PWD/avenv uv pip install -q --prerelease=allow flash-attn-4
  else
    python3 -m venv avenv && ./avenv/bin/pip -q install -U pip torch triton numpy && ./avenv/bin/pip -q install --pre flash-attn-4
  fi
fi
PY=./avenv/bin/python
if ! $PY -c "import torch; torch.cuda.init()" 2>/dev/null; then
  CU=$($PY -c "import torch; print(torch.version.cuda.replace('.', '-'))")
  apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq cuda-compat-$CU >/dev/null 2>&1
  export LD_LIBRARY_PATH=/usr/local/cuda-${CU/-/.}/compat:${LD_LIBRARY_PATH:-}
fi
{
  echo "image: vllm/vllm-openai:latest (RunPod)"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader
  echo "bench venv: $($PY -c 'import torch,triton;print("torch",torch.__version__,"cuda",torch.version.cuda,"triton",triton.__version__)')"
  echo "flash-attn-4: $(VIRTUAL_ENV=$PWD/avenv uv pip show flash-attn-4 2>/dev/null | awk '/^Version/{print $2}')$(./avenv/bin/pip show flash-attn-4 2>/dev/null | awk '/^Version/{print $2}')"
  echo "image vllm: $(python3 -c 'import vllm,torch;print(vllm.__version__,"torch",torch.__version__)' 2>/dev/null)"
  echo "spec model: ${SPEC_MODEL:-unset}"
  $PY - <<'EOF'
import torch
from torch.profiler import profile, ProfilerActivity
F = torch.nn.functional.scaled_dot_product_attention
q = torch.randn(16, 8192, 16, 128, dtype=torch.bfloat16, device="cuda")   # attn_peak_bench layout [B,S,H,D]
for c in (False, True):
    f = lambda: F(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2), is_causal=c)
    f(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        f(); torch.cuda.synchronize()
    names = sorted({e.name[:100] for e in p.events() if str(e.device_type).endswith("CUDA")})
    print(f"torch_sdpa causal={c} kernels: {names}")
EOF
} > runs/followup2/${TAG}_stack_extra.txt 2>&1
cat runs/followup2/${TAG}_stack_extra.txt
if [ -n "${KERNSUM_DIR:-}" ]; then
  NSYS=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)
  if [ -z "$NSYS" ]; then
    apt-get update -qq >/dev/null 2>&1
    apt-get install -y -qq $(apt-cache search "^nsight-systems-20[0-9][0-9]" | awk '{print $1}' | sort -V | tail -1) >/dev/null 2>&1
    NSYS=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)
  fi
  mkdir -p runs/followup2/kernsum
  for r in "$KERNSUM_DIR"/*.nsys-rep; do
    n=$(basename "$r" .nsys-rep)
    $NSYS stats --report cuda_gpu_kern_sum --format csv --force-export=true -o runs/followup2/kernsum/$n "$r" > /dev/null 2>&1
    echo "$n: $(ls runs/followup2/kernsum/${n}* 2>/dev/null | head -1)"
  done
  $NSYS --version > runs/followup2/kernsum/nsys_version.txt 2>&1
fi
PY=$PY bash nvidia_followup_node.sh $TAG $ROLE
