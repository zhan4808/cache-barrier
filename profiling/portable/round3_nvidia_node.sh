#!/bin/bash
# Round 3 on one NVIDIA GPU, as root inside vllm/vllm-openai:v0.35.0 (the image round 2 ran as :latest).
#   SPEC_MODEL=RedHatAI/gpt-oss-20b-speculator.eagle3 bash round3_nvidia_node.sh <tag> <b200|h100>
# Items from the round-3 brief, in run order:
#   h100 only: (2) gpt-oss 3:1 random at C = 64 128 192, 3 sessions each, on the node's first vLLM server
#   (3) E4 Llama step, b1 KV 1k/4k, fused + compiled, torch SDPA vs FlashInfer's decode kernel, 3 fresh processes
#       each; one nsys trace of each fused b1 KV-1k step; Triton GEMV (split-K, pipelined) vs cuBLAS, 2 processes
#   (5) vLLM serving Llama-3.2-1B at one user (llama1b_engine.sh), with an nsys trace of its decode steps
#   (1) gpt-oss through the chat endpoint: base / EAGLE-3 / n-gram, temperature 0 and default (gptoss_vllm_bench_v2.sh chat)
#   SGLANG=1: SGLang at one user too (h100 runs it inside item 5, b200 last)
# Bench venv (avenv) pinned to round 2's: torch 2.15.0, triton 3.9.0, plus flashinfer-python. If FlashInfer's decode
# kernel will not build there, item 3 runs both attention paths in the image's own Python instead (its torch is
# recorded in each JSON). TEARDOWN_CUPTI=1 is decode_floor_bench.py's default.
set -u
TAG=${1:?tag}; ROLE=${2:?b200|h100}
cd "$(dirname "$0")"; O=runs/round3; mkdir -p $O/gptoss $O/engine ~/nsys3
tr '\0' '\n' < /proc/1/environ | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' | grep -vE '^(PUBLIC_KEY|HOSTNAME|RUNPOD_[A-Z_]*KEY)=' \
  | sed "s/'/'\\\\''/g; s/^\([^=]*\)=\(.*\)$/export \1='\2'/" > ~/envrc
. ~/envrc
exec 9>/tmp/round3.lock; flock -n 9 || { echo "another copy is running"; exit 1; }
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -lms 1000 > $O/clocks_${TAG}.csv &
LOG=$!
step() { echo "$(date -u +%H:%M:%S) $*"; }

# --- the node's first vLLM server: item 2 on the H100 ---
if [ $ROLE = h100 ]; then
  step "item 2: gpt-oss hic"
  OUTD=$O/gptoss bash gptoss_vllm_bench_v2.sh $TAG hic
fi

# --- bench venv, FlashInfer, nsys ---
step "setup"
command -v uv >/dev/null || pip install -q uv
if [ ! -x avenv/bin/python ]; then
  uv venv -q avenv --python 3.12 && VIRTUAL_ENV=$PWD/avenv uv pip install -q torch==2.15.0 triton==3.9.0 numpy
fi
VIRTUAL_ENV=$PWD/avenv uv pip install -q flashinfer-python torch==2.15.0 > $O/${TAG}_flashinfer_install.log 2>&1
# Triton builds its launcher against Python.h: without it torch.compile and every Triton kernel in the venv fail
# (round 3's first B200 pass ran before this line existed; see runs/README.md)
[ -f /usr/include/python3.12/Python.h ] || { apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-dev >/dev/null 2>&1; }
NSYS=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)
if [ -z "$NSYS" ]; then
  apt-get update -qq >/dev/null 2>&1
  apt-get install -y -qq $(apt-cache search "^nsight-systems-20[0-9][0-9]" | awk '{print $1}' | sort -V | tail -1) >/dev/null 2>&1
  NSYS=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)
fi
FI_TEST='import torch,flashinfer
q=torch.randn(32,64,dtype=torch.bfloat16,device="cuda"); k=torch.randn(8,1024,64,dtype=torch.bfloat16,device="cuda")
o=flashinfer.single_decode_with_kv_cache(q,k,k,kv_layout="HND")
r=torch.nn.functional.scaled_dot_product_attention(q.view(1,32,1,64),k[None],k[None],enable_gqa=True).view(32,64)
print("flashinfer",flashinfer.__version__,"max err",(o-r).abs().max().item())'
PY=./avenv/bin/python
if ! $PY -c "$FI_TEST" > $O/${TAG}_flashinfer_test.txt 2>&1; then
  echo "avenv flashinfer failed; item 3 E4 uses the image python" >> $O/${TAG}_flashinfer_test.txt
  python3 -c "$FI_TEST" >> $O/${TAG}_flashinfer_test.txt 2>&1 && PY=python3
fi
{
  echo "image: vllm/vllm-openai:v0.35.0"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader
  echo "avenv: $(./avenv/bin/python -c 'import torch,triton;print("torch",torch.__version__,"triton",triton.__version__)' 2>&1)"
  echo "item-3 E4 python: $PY ($($PY -c 'import torch,flashinfer;print("torch",torch.__version__,"flashinfer",flashinfer.__version__)' 2>&1 | tail -1))"
  echo "image vllm: $(python3 -c 'import vllm,torch;print(vllm.__version__,"torch",torch.__version__)' 2>/dev/null)"
  echo "nsys: $($NSYS --version 2>/dev/null)"
  echo "nproc: $(nproc); cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"
} > $O/${TAG}_stack.txt 2>&1

# --- item 3: decode attention kernel and tuned GEMV ---
step "item 3: E4"
for attn in sdpa flashinfer; do for i in 1 2 3; do
  $PY decode_floor_bench.py --only llama --attn $attn --e4 'b=1;kv=1024,4096;fused=1' \
    --out $O/${TAG}_E4_${attn}_$i.json > $O/${TAG}_E4_${attn}_$i.log 2>&1
done; done
step "item 3: nsys"
for attn in sdpa flashinfer; do
  $NSYS profile -t cuda --cuda-graph-trace=node -f true -o ~/nsys3/${TAG}_e4_b1_kv1k_fused_$attn \
    $PY nsys_e4.py 1 1024 fused --attn $attn > $O/${TAG}_nsys_e4_$attn.log 2>&1
  $NSYS export --type sqlite -f true -o ~/nsys3/${TAG}_e4_b1_kv1k_fused_$attn.sqlite ~/nsys3/${TAG}_e4_b1_kv1k_fused_$attn.nsys-rep >> $O/${TAG}_nsys_e4_$attn.log 2>&1
done
mkdir -p $O/kernsum
python3 kernsum_replay.py $O/kernsum ~/nsys3/${TAG}_e4_b1_kv1k_fused_*.sqlite > $O/${TAG}_kernsum.log 2>&1
step "item 3: GEMV"
for i in 1 2; do ./avenv/bin/python gemv_splitk.py --out $O/${TAG}_gemvsplitk_$i.json > $O/${TAG}_gemvsplitk_$i.log 2>&1; done

# --- item 5: production engine at batch 1 ---
step "item 5: engine"
S5=0; [ $ROLE = h100 ] && S5=${SGLANG:-0}
NSYS=$NSYS SGLANG=$S5 bash llama1b_engine.sh $TAG

# --- item 1: chat endpoint ---
step "item 1: gpt-oss chat"
OUTD=$O/gptoss bash gptoss_vllm_bench_v2.sh $TAG chat

if [ $ROLE = b200 ] && [ "${SGLANG:-0}" = 1 ]; then
  step "item 5: SGLang"
  SKIP_VLLM=1 SGLANG=1 bash llama1b_engine.sh $TAG
fi
kill $LOG; step ROUND3_NODE_DONE
