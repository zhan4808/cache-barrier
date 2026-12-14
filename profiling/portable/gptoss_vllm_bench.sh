#!/bin/bash
# gpt-oss-20b on one GPU with vLLM: output tokens/s per GPU at a given per-user decode speed.
# Sweeps client concurrency at two input:output mixes (3:1 and 8:1); per-user speed = 1000 / median
# TPOT (ms). summarize_extra_runs.py interpolates the GPU throughput at 50 and 100 tok/s per user.
#   usage (on the GPU node): bash gptoss_vllm_bench.sh <tag>
set -u
TAG=${1:-h100sxm}
cd "$(dirname "$0")"; mkdir -p runs/gptoss
MODEL=openai/gpt-oss-20b
# use the image's vLLM if there is one (vllm/vllm-openai container), else a fresh venv
if python3 -c "import vllm" 2>/dev/null; then PY=python3; VLLM=vllm; else
  [ -d vvenv ] || { python3 -m venv vvenv; ./vvenv/bin/pip -q install -U pip uv; ./vvenv/bin/uv pip -q install --python ./vvenv/bin/python vllm; }
  PY=./vvenv/bin/python; VLLM=./vvenv/bin/vllm; fi
SUDO=$(command -v sudo >/dev/null && echo sudo)
if ! $PY -c "import torch; torch.cuda.init()" 2>/dev/null; then   # driver older than the wheel's CUDA
  . /etc/os-release
  [ -f /usr/share/keyrings/cuda-archive-keyring.gpg ] || { wget -q -O /tmp/k.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID/./}/x86_64/cuda-keyring_1.1-1_all.deb && $SUDO dpkg -i /tmp/k.deb >/dev/null && $SUDO apt-get update -qq >/dev/null 2>&1; }
  CU=$($PY -c "import torch; print(torch.version.cuda.replace('.', '-'))")
  $SUDO apt-get install -y -qq cuda-compat-$CU >/dev/null 2>&1
  export LD_LIBRARY_PATH=/usr/local/cuda-${CU/-/.}/compat:${LD_LIBRARY_PATH:-}
fi
$PY -c "import vllm,torch;print('stack vllm',vllm.__version__,'torch',torch.__version__,torch.version.cuda)" | tee runs/gptoss/${TAG}_stack.txt
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv >> runs/gptoss/${TAG}_stack.txt
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -lms 1000 > runs/gptoss/clocks_${TAG}.csv &
LOG=$!

$VLLM serve $MODEL --max-model-len 16384 --gpu-memory-utilization 0.92 --port 8000 > runs/gptoss/${TAG}_server.log 2>&1 &
SRV=$!
for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null && break; sleep 5; done

for MIX in 3072:1024 8192:1024; do
  IN=${MIX%%:*}; OUT=${MIX#*:}
  for C in 1 4 8 16 32 48 64 96 128 192 256; do
    N=$(( C*3 > 16 ? C*3 : 16 ))
    $VLLM bench serve --model $MODEL --port 8000 --dataset-name random \
      --random-input-len $IN --random-output-len $OUT --ignore-eos \
      --num-prompts $N --max-concurrency $C --percentile-metrics ttft,tpot,itl,e2el \
      --save-result --result-dir runs/gptoss --result-filename ${TAG}_in${IN}_out${OUT}_c${C}.json \
      > runs/gptoss/${TAG}_in${IN}_out${OUT}_c${C}.log 2>&1
    # stop the sweep once per-user speed has fallen well below 50 tok/s
    $PY - runs/gptoss/${TAG}_in${IN}_out${OUT}_c${C}.json <<'EOF' || break
import json,sys
d=json.load(open(sys.argv[1])); s=1000/d["median_tpot_ms"]
print(f"C={d.get('max_concurrency')} per-user {s:.1f} tok/s  out {d['output_throughput']:.0f} tok/s/GPU")
sys.exit(0 if s > 35 else 1)
EOF
  done
done
kill $SRV $LOG
echo DONE
