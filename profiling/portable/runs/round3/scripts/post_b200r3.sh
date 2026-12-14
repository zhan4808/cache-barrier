#!/bin/bash
# B200 end of round 3, reordered to fit the RunPod balance (n-gram is the least important piece of item 1):
# (a) when the node script starts the n-gram chat server, stop it so the node script ends;
# (b) item 3's E4 and GEMV again: the first pass ran before python3.12-dev was installed, so Triton could not build its
#     launcher and torch.compile (the compiled column) and the Triton GEMVs failed; first-pass files are kept as *_nohdr;
# (c) the n-gram chat points on their own server start (CHAT_SERVERS=ngram).
cd /root/pp; . ~/envrc
O=runs/round3; G=$O/gptoss
until [ -f $G/b200r3_chat_ngram_server.log ] || grep -q ROUND3_NODE_DONE driver.log; do sleep 5; done
if ! grep -q ROUND3_NODE_DONE driver.log; then sleep 2; pkill -f 'method":"ngram' ; echo "$(date +%T) stopped the n-gram server start"; fi
while ! grep -q ROUND3_NODE_DONE driver.log; do sleep 10; done
sleep 5; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill $p; done; sleep 5
[ -f $G/b200r3_chat_ngram_server.log ] && mv $G/b200r3_chat_ngram_server.log $G/b200r3_chat_ngram_server_stopped.log
for f in $O/b200r3_E4_*_[123].json $O/b200r3_E4_*_[123].log $O/b200r3_gemvsplitk_[12].json $O/b200r3_gemvsplitk_[12].log; do
  [ -f $f ] && mv $f ${f%.*}_nohdr.${f##*.}; done
echo "$(date +%T) E4 + GEMV rerun"
for attn in sdpa flashinfer; do for i in 1 2 3; do
  ./avenv/bin/python decode_floor_bench.py --only llama --attn $attn --e4 'b=1;kv=1024,4096;fused=1' \
    --out $O/b200r3_E4_${attn}_$i.json > $O/b200r3_E4_${attn}_$i.log 2>&1
done; done
for i in 1 2; do ./avenv/bin/python gemv_splitk.py --out $O/b200r3_gemvsplitk_$i.json > $O/b200r3_gemvsplitk_$i.log 2>&1; done
echo "$(date +%T) POST_B200R3_E4_GEMV_DONE"
for f in $G/clocks_b200r3_chat.csv $G/b200r3_chat_stack.txt; do [ -f $f ] && cp $f ${f%.*}_eagle3_base.${f##*.}; done
CHAT_SERVERS=ngram OUTD=$G SPEC_MODEL=RedHatAI/gpt-oss-20b-speculator.eagle3 bash gptoss_vllm_bench_v2.sh b200r3 chat > $G/b200r3_chat_ngram_driver.log 2>&1
for f in $G/clocks_b200r3_chat.csv; do cp $f ${f%.*}_ngram.${f##*.}; done
echo "$(date +%T) POST_B200R3_DONE"
