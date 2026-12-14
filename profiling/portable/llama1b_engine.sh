#!/bin/bash
# Round 3, item 5: a production engine at batch 1. vLLM (and SGLang if it installs) serving Llama-3.2-1B in bf16 with
# CUDA graphs on (the default), one user, 256 tokens in / 512 out, 3 sessions; then one nsys trace of vLLM's decode
# steps (vllm_decode_trace.py). Puts an engine next to torch.compile, Hazy and E4 on the per-step ladder.
#   bash llama1b_engine.sh <tag>   (NSYS=<path to nsys> to trace; SGLANG=1 to try SGLang in its own venv; SKIP_VLLM=1)
# Results: runs/round3/engine/<tag>_<engine>_c1_s<K>.json, <tag>_vllm_decode_trace.json
set -u
TAG=${1:?tag}
cd "$(dirname "$0")"; O=runs/round3/engine; mkdir -p $O
M=unsloth/Llama-3.2-1B-Instruct   # ungated copy of meta-llama/Llama-3.2-1B-Instruct, as in mk_node.sh
DS="--dataset-name random --random-input-len 256 --random-output-len 512 --ignore-eos"
if [ "${SKIP_VLLM:-0}" != 1 ]; then
  python3 -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)" > $O/${TAG}_stack.txt
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> $O/${TAG}_stack.txt
fi
wait_up() { for i in $(seq 1 120); do curl -sf localhost:$1/health >/dev/null && return 0; kill -0 $2 2>/dev/null || return 1; sleep 5; done; return 1; }
run3() {  # $1 engine label, $2 port, rest = extra bench args
  local E=$1 P=$2; shift 2
  vllm bench serve --model $M --port $P "$@" $DS --num-prompts 4 --max-concurrency 1 --seed 999 > /dev/null 2>&1   # warm-up
  for K in 1 2 3; do
    vllm bench serve --model $M --port $P "$@" $DS --num-prompts 10 --max-concurrency 1 --seed $((100 + K)) \
      --percentile-metrics ttft,tpot,itl,e2el --save-result --result-dir $O --result-filename ${TAG}_${E}_c1_s$K.json \
      > $O/${TAG}_${E}_c1_s$K.log 2>&1
  done
}
if [ "${SKIP_VLLM:-0}" != 1 ]; then   # SKIP_VLLM=1: SGLang only
vllm serve $M --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.5 --no-enable-prefix-caching --port 8001 \
  > $O/${TAG}_vllm_server.log 2>&1 &
SRV=$!
wait_up 8001 $SRV && run3 vllm 8001
kill $SRV; wait $SRV 2>/dev/null; sleep 5
if [ -n "${NSYS:-}" ]; then   # decode steps under nsys, engine in-process so the trace sees the model runner
  VLLM_ENABLE_V1_MULTIPROCESSING=0 $NSYS profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop -f true -o $HOME/nsys3/${TAG}_vllm_llama1b python3 vllm_decode_trace.py run $M \
    > $O/${TAG}_vllm_nsys.log 2>&1
  $NSYS export --type sqlite -f true -o $HOME/nsys3/${TAG}_vllm_llama1b.sqlite $HOME/nsys3/${TAG}_vllm_llama1b.nsys-rep >> $O/${TAG}_vllm_nsys.log 2>&1
  python3 vllm_decode_trace.py analyze $HOME/nsys3/${TAG}_vllm_llama1b.sqlite $O/${TAG}_vllm_decode_trace.json >> $O/${TAG}_vllm_nsys.log 2>&1
fi
fi
if [ "${SGLANG:-}" = 1 ]; then   # optional: SGLang in its own venv, 15 min cap on the install
  if [ ! -x ~/sgv/bin/python ]; then
    timeout 900 bash -c 'uv venv -q ~/sgv --python 3.12 && VIRTUAL_ENV=~/sgv uv pip install -q "sglang[all]"' > $O/${TAG}_sglang_install.log 2>&1
  fi
  if ~/sgv/bin/python -c "import sglang" 2>/dev/null; then
    ~/sgv/bin/python -c "import sglang,torch;print('sglang',sglang.__version__,'torch',torch.__version__)" >> $O/${TAG}_stack.txt
    ~/sgv/bin/python -m sglang.launch_server --model-path $M --dtype bfloat16 --port 30000 --disable-radix-cache \
      --mem-fraction-static 0.5 > $O/${TAG}_sglang_server.log 2>&1 &
    SRV=$!
    wait_up 30000 $SRV && run3 sglang 30000 --backend openai --endpoint /v1/completions
    kill $SRV; wait $SRV 2>/dev/null; pkill -f sglang.launch_server; sleep 5
  else
    echo "sglang: install failed or timed out (see ${TAG}_sglang_install.log)" >> $O/${TAG}_stack.txt
  fi
fi
echo LLAMA1B_ENGINE_DONE
