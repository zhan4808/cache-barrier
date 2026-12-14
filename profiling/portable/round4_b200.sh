#!/bin/bash
# Round 4, B200 only: gpt-oss-20b through the chat endpoint at high load, base vs EAGLE-3, default sampling.
#   bash round4_b200.sh <tag>      (root inside vllm/vllm-openai:v0.35.0, the image of round 3 item 1)
# Same servers and client as round 3 item 1 (gptoss_vllm_bench_v2.sh chat; EAGLE-3 = RedHatAI/gpt-oss-20b-speculator.eagle3,
# 3 draft tokens), at the server's default sampling only:
#   random 3:1 (3072 in / 1024 out, +-50%, --ignore-eos) at C = 128 192 256, then C = 64 to tie this node to round 3's points
#   ShareGPT at C = 128 192
# 3 sessions per point, 4 x C prompts per session, a 256-prompt warmup at C = 256 on each server. EAGLE-3 server first.
# Results: runs/round4/gptoss/<tag>_chat_<base|eagle3>_<in3072_out1024|sharegpt>_tdef_c<C>_s<K>.json
set -u
TAG=${1:?tag}
cd "$(dirname "$0")"; O=runs/round4; mkdir -p $O/gptoss
{ echo "image: vllm/vllm-openai:v0.35.0"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader
  lscpu | grep -E '^(Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\))'
  echo "nproc $(nproc)  cgroup cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"; } > $O/${TAG}_node.txt 2>&1
echo "$(date -u +%H:%M:%S) start"
OUTD=$O/gptoss SPEC_MODEL=RedHatAI/gpt-oss-20b-speculator.eagle3 CHAT_SERVERS="eagle3 base" CHAT_T=tdef \
  CHAT_DATA="random sharegpt" CHAT_R3_C="128 192 256 64" CHAT_SG_C="128 192" CHAT_WARM_C=256 CHAT_WARM_N=256 \
  bash gptoss_vllm_bench_v2.sh $TAG chat
echo "$(date -u +%H:%M:%S) ROUND4_DONE"
