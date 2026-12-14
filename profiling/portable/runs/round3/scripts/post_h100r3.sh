#!/bin/bash
# after the round-3 node script: item 2 again on a new server whose Triton cache already holds the routing kernels
# that the first server compiled while serving; log new cubins per minute during it
cd /root/pp; . ~/envrc
while ! grep -q ROUND3_NODE_DONE driver.log; do sleep 30; done
C=$(ls -d /root/.cache/vllm/torch_compile_cache/torch_aot_compile/*/inductor_cache/triton/0 | head -1)
O=runs/round3/gptoss
find $C -name "*.cubin" | wc -l > $O/h100r3b_cubins_before.txt
date -u +%s > /tmp/hic2_start
OUTD=$O bash gptoss_vllm_bench_v2.sh h100r3b hic > $O/h100r3b_hic_driver.log 2>&1
find $C -name "*.cubin" -newermt "@$(cat /tmp/hic2_start)" -printf "%TH:%TM\n" | sort | uniq -c > $O/h100r3b_cubins_during.txt
find $C -newermt "2026-12-14 17:55" -name "*.json" ! -name "__grp__*" -printf "%TY-%Tm-%Td %TH:%TM:%TS " -exec python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('name'))" {} \; > $O/h100r3_triton_compiles.txt 2>/dev/null
echo POST_H100R3_DONE
