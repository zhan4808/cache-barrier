#!/bin/bash
# gpt-oss-20b v2: the round-1 sweep with the reviewers' fixes. Copy into profiling/portable/.
#   bash gptoss_vllm_bench_v2.sh <tag>
# - varied lengths (random, range ratio 0.5) at 3:1 and 8:1, plus a ShareGPT pass for real prompts
# - a discarded warmup run before each 3:1 point, 3 sessions per 3:1 point, prompts >= 4x concurrency (min 32)
# - a second server with speculative decoding: EAGLE-3 if SPEC_MODEL names a draft head, else n-gram
# Per-user speed = 1000 / median TPOT. Results: runs/gptoss_v2/<tag>_<mode>_<mix>_c<C>_s<k>.json
# Changes from the brief's draft:
# - start_server gives up as soon as the server process dies, instead of waiting 20 min
# - if the EAGLE-3 server fails to start, it falls back to n-gram (the brief asks for that; the draft
#   only fell back when SPEC_MODEL was unset); <tag>_spec_method.txt records which one ran
# - each server is waited out after kill, so the next one starts on a free GPU
# - ShareGPT also at concurrency 8 on the base server, and at 8 and 32 on the speculative server:
#   random-token prompts give speculation little to match, so the 3:1 random points understate it
# - n-gram fallback runs ShareGPT only (with caching off, random prompts give it nothing to match)
# - `bash gptoss_vllm_bench_v2.sh <tag> lowc`: concurrency 1 and 4 (3:1, warmup + 3 sessions) on a fresh base server
# - prefix caching off on both servers and a distinct --seed per point and session: with vLLM's default
#   automatic prefix caching and the default seed 0, every session sent the same prompts, so sessions 2-3
#   skipped prefill (per-user speed 183 vs 104 tok/s at C=8 on H100). The round-1 sweep had the same issue.
set -u
TAG=${1:?tag}
cd "$(dirname "$0")"; mkdir -p runs/gptoss_v2; OUTD=runs/gptoss_v2
MODEL=openai/gpt-oss-20b
if python3 -c "import vllm" 2>/dev/null; then VLLM=vllm; PY=python3; else VLLM=./vvenv/bin/vllm; PY=./vvenv/bin/python; fi
[ -f ShareGPT_V3.json ] || curl -sL -o ShareGPT_V3.json https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
X=$([ "${2:-}" = lowc ] && echo _lowc)   # lowc pass keeps its own stack and clock files
$PY -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)" > $OUTD/${TAG}${X}_stack.txt
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv >> $OUTD/${TAG}${X}_stack.txt
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw --format=csv -lms 1000 > $OUTD/clocks_${TAG}${X}.csv &
LOG=$!
start_server() {  # $1 = mode label, rest = extra args
  local M=$1; shift
  $VLLM serve $MODEL --max-model-len 16384 --gpu-memory-utilization 0.92 --port 8000 --no-enable-prefix-caching "$@" > $OUTD/${TAG}_${M}_server.log 2>&1 &
  SRV=$!
  for i in $(seq 1 240); do
    curl -sf localhost:8000/health >/dev/null && return 0
    kill -0 $SRV 2>/dev/null || return 1
    sleep 5
  done
  return 1
}
stop_server() { kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 10; }
bench() {  # $1 mode, $2 label, $3 concurrency, $4 session, rest = dataset args
  local M=$1 LBL=$2 C=$3 K=$4; shift 4
  local N=$(( C*4 > 32 ? C*4 : 32 ))
  $VLLM bench serve --model $MODEL --port 8000 "$@" --num-prompts $N --max-concurrency $C --seed $(( C * 10 + K )) \
    --percentile-metrics ttft,tpot,itl,e2el --save-result --result-dir $OUTD \
    --result-filename ${TAG}_${M}_${LBL}_c${C}_s${K}.json > $OUTD/${TAG}_${M}_${LBL}_c${C}_s${K}.log 2>&1
}
DS3_="--dataset-name random --random-input-len 3072 --random-output-len 1024 --random-range-ratio 0.5 --ignore-eos"
SG="--dataset-name sharegpt --dataset-path ShareGPT_V3.json --sharegpt-output-len 1024"
sweep() {  # $1 mode, $2 concurrency list for 3:1, $3 = full|short
  local M=$1 CL=$2 FULL=$3
  DS3="--dataset-name random --random-input-len 3072 --random-output-len 1024 --random-range-ratio 0.5 --ignore-eos"
  DS8="--dataset-name random --random-input-len 8192 --random-output-len 1024 --random-range-ratio 0.5 --ignore-eos"
  for C in $CL; do   # 3:1, warmup + 3 sessions per point
    $VLLM bench serve --model $MODEL --port 8000 $DS3 --num-prompts $C --max-concurrency $C --seed 99999 > /dev/null 2>&1
    for K in 1 2 3; do bench $M in3072_out1024 $C $K $DS3; done
  done
  if [ "$FULL" = full ]; then
    for C in $CL; do bench $M in8192_out1024 $C 1 $DS8; done   # 8:1, one session per point
    for C in 8 32 64 128; do bench $M sharegpt $C 1 $SG; done
  else
    for C in 8 32; do bench $M sharegpt $C 1 $SG; done
  fi
}
if [ "${2:-}" = lowc ]; then   # single-user end of the curve, added after the main sweep (own server start)
  start_server base_lowc && for C in 1 4; do
    $VLLM bench serve --model $MODEL --port 8000 $DS3_ --num-prompts $C --max-concurrency $C --seed 99999 > /dev/null 2>&1
    for K in 1 2 3; do bench base in3072_out1024 $C $K $DS3_; done
  done
  stop_server; kill $LOG; echo GPTOSS_V2_LOWC_DONE; exit 0
fi
start_server base && sweep base "8 16 32 64 128 192" full; stop_server
SM=none
if [ -n "${SPEC_MODEL:-}" ]; then
  SPEC="{\"method\":\"eagle3\",\"model\":\"$SPEC_MODEL\",\"num_speculative_tokens\":3}"
  if start_server spec_eagle3 --speculative-config "$SPEC"; then SM=eagle3; else stop_server; fi
fi
if [ $SM = none ]; then
  SPEC='{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4}'
  start_server spec_ngram --speculative-config "$SPEC" && SM=ngram
fi
echo "spec method: $SM ${SPEC_MODEL:-}" | tee $OUTD/${TAG}_spec_method.txt >> $OUTD/${TAG}_stack.txt
if [ $SM = eagle3 ]; then sweep spec_$SM "4 8 16 32" short
elif [ $SM = ngram ]; then for C in 8 32; do bench spec_$SM sharegpt $C 1 $SG; done   # n-gram on random tokens measures only overhead
fi
stop_server
kill $LOG; echo GPTOSS_V2_DONE
