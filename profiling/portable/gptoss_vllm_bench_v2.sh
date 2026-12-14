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
# Round 3 (OUTD=runs/round3/gptoss):
# - `<tag> chat`: every request through /v1/chat/completions (--backend openai-chat), so gpt-oss sees its chat
#   template; the earlier spec runs used /v1/completions with raw prompts. Base, EAGLE-3 (SPEC_MODEL, k=3) and
#   n-gram servers; ShareGPT at C = 1 8 32 64 and random 3:1 at C = 8 32 64 on base and EAGLE-3, n-gram on ShareGPT
#   at C = 8 32; every point at --temperature 0 and at the server's default sampling, 3 sessions each.
#   Files: <tag>_chat_<server>_<data>_<t0|tdef>_c<C>_s<K>.json
# - `<tag> hic`: the v2 3:1 random points at C = 64 128 192 again, 3 sessions each, on a fresh server
# Round 4 (round4_b200.sh): `chat` with its lists set from the environment, defaults = round 3's:
#   CHAT_T (t0 tdef), CHAT_DATA order (sharegpt random), CHAT_SG_C (1 8 32 64), CHAT_R3_C (8 32 64),
#   warmup CHAT_WARM_N prompts at CHAT_WARM_C (64 at 32). Each session appends the Triton cache's cubin count to
#   <tag>_chat_cubins.txt.
set -u
TAG=${1:?tag}
OUTD=${OUTD:-runs/gptoss_v2}
cd "$(dirname "$0")"; mkdir -p $OUTD
MODEL=openai/gpt-oss-20b
if python3 -c "import vllm" 2>/dev/null; then VLLM=vllm; PY=python3; else VLLM=./vvenv/bin/vllm; PY=./vvenv/bin/python; fi
[ -f ShareGPT_V3.json ] || curl -sL -o ShareGPT_V3.json https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
X=$([ -n "${2:-}" ] && echo _$2)   # lowc / chat / hic passes keep their own stack and clock files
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
if [ "${2:-}" = hic ]; then   # round 3: 3 sessions per point at high concurrency on a fresh server
  start_server base_hic && for C in 64 128 192; do
    $VLLM bench serve --model $MODEL --port 8000 $DS3_ --num-prompts $C --max-concurrency $C --seed 99999 > /dev/null 2>&1
    for K in 1 2 3; do bench base_hic in3072_out1024 $C $K $DS3_; done
  done
  stop_server; kill $LOG; echo GPTOSS_HIC_DONE; exit 0
fi
if [ "${2:-}" = chat ]; then   # round 3: chat endpoint, temperature 0 and default, base / EAGLE-3 / n-gram
  CH="--backend openai-chat --endpoint /v1/chat/completions"
  cbench() {  # $1 server, $2 data label, $3 C, $4 session, $5 t0|tdef, rest = dataset args
    local M=$1 LBL=$2 C=$3 K=$4 T=$5; shift 5
    local N=$(( C*4 > 32 ? C*4 : 32 )); [ $C = 1 ] && N=12
    local TA=""; [ $T = t0 ] && TA="--temperature 0"
    $VLLM bench serve --model $MODEL --port 8000 $CH "$@" $TA --num-prompts $N --max-concurrency $C --seed $(( C * 10 + K )) \
      --percentile-metrics ttft,tpot,itl,e2el --save-result --result-dir $OUTD \
      --result-filename ${TAG}_chat_${M}_${LBL}_${T}_c${C}_s${K}.json > $OUTD/${TAG}_chat_${M}_${LBL}_${T}_c${C}_s${K}.log 2>&1
    # lazy Triton compiles during serving (round 3 item 2): the cache's cubin count after every session
    echo "$(date -u +%T) $M $LBL $T c$C s$K $(find ~/.triton/cache -name '*.cubin' 2>/dev/null | wc -l)" >> $OUTD/${TAG}_chat_cubins.txt
  }
  csweep() {  # $1 server, $2 = full|ngram
    $VLLM bench serve --model $MODEL --port 8000 $CH $DS3_ --num-prompts ${CHAT_WARM_N:-64} --max-concurrency ${CHAT_WARM_C:-32} \
      --seed 99999 > /dev/null 2>&1
    for T in ${CHAT_T:-t0 tdef}; do
      if [ $2 = full ]; then
        for D in ${CHAT_DATA:-sharegpt random}; do
          if [ $D = sharegpt ]; then for C in ${CHAT_SG_C:-1 8 32 64}; do for K in 1 2 3; do cbench $1 sharegpt $C $K $T $SG; done; done
          else for C in ${CHAT_R3_C:-8 32 64}; do for K in 1 2 3; do cbench $1 in3072_out1024 $C $K $T $DS3_; done; done; fi
        done
      else
        for C in 8 32; do for K in 1 2 3; do cbench $1 sharegpt $C $K $T $SG; done; done
      fi
    done
  }
  SPEC="{\"method\":\"eagle3\",\"model\":\"${SPEC_MODEL:?SPEC_MODEL}\",\"num_speculative_tokens\":3}"
  CS=" ${CHAT_SERVERS:-eagle3 base ngram} "   # CHAT_SERVERS=ngram runs one server only (B200 round 3 ran n-gram last, apart)
  case "$CS" in *" eagle3 "*) start_server chat_eagle3 --speculative-config "$SPEC" && csweep eagle3 full; stop_server;; esac
  case "$CS" in *" base "*) start_server chat_base && csweep base full; stop_server;; esac
  case "$CS" in *" ngram "*) start_server chat_ngram --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4}' \
    && csweep ngram ngram; stop_server;; esac
  kill $LOG; echo GPTOSS_CHAT_DONE; exit 0
fi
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
