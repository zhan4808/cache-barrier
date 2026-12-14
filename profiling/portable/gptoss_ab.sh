#!/bin/bash
# A/B for the round-1 gpt-oss sweep: round 1's exact settings (fixed 3072 in / 1024 out, --seed 0,
# --ignore-eos, prompts = max(3C, 16), concurrency 1 4 8 16 32 48 64 in that order on one server), first
# with vLLM's default prefix caching on (as round 1 ran), then with it off.
# With seed 0 and fixed lengths, vLLM's random dataset gives prompt i the same tokens whatever the prompt
# count, so each round-1 point began with the previous point's prompts (checked in vLLM 0.35).
#   bash gptoss_ab.sh <tag>      -> runs/gptoss_v2/ab/<tag>_ab_cache{on,off}_c<C>.json
set -u
TAG=${1:?tag}
cd "$(dirname "$0")"; OUTD=runs/gptoss_v2/ab; mkdir -p $OUTD
MODEL=openai/gpt-oss-20b
python3 -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)" > $OUTD/${TAG}_ab_stack.txt
for CACHE in on off; do
  X=$([ $CACHE = off ] && echo --no-enable-prefix-caching)
  vllm serve $MODEL --max-model-len 16384 --gpu-memory-utilization 0.92 --port 8000 $X > $OUTD/${TAG}_ab_cache${CACHE}_server.log 2>&1 &
  SRV=$!; ok=0
  for i in $(seq 1 240); do curl -sf localhost:8000/health >/dev/null && { ok=1; break; }; kill -0 $SRV 2>/dev/null || break; sleep 5; done
  if [ $ok = 1 ]; then
    for C in 1 4 8 16 32 48 64; do
      N=$(( 3*C > 16 ? 3*C : 16 ))
      vllm bench serve --model $MODEL --port 8000 --dataset-name random --random-input-len 3072 --random-output-len 1024 \
        --ignore-eos --seed 0 --num-prompts $N --max-concurrency $C --percentile-metrics ttft,tpot,itl,e2el \
        --save-result --result-dir $OUTD --result-filename ${TAG}_ab_cache${CACHE}_c${C}.json > $OUTD/${TAG}_ab_cache${CACHE}_c${C}.log 2>&1
    done
  fi
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 10
done
echo GPTOSS_AB_DONE
