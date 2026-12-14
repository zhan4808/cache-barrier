#!/bin/bash
# after round3_amd_node.sh: attention kernel names per backend, one fresh process each (in one process only the first
# torch.profiler session recorded kernels on this stack)
cd ~/pp; . ~/envrc
while ! grep -q ROUND3_AMD_DONE driver.log; do sleep 15; done
for be in flash_attn aiter_fa torch_sdpa; do
python3 - $be <<'PY' >> runs/round3/mi350x3_kernel_names.txt 2>/dev/null
import sys, torch
from torch.profiler import profile, ProfilerActivity
import attn_peak_bench as A
be = sys.argv[1]; B = A.make_backends()
q = torch.randn(2, 8192, 16, 128, dtype=torch.bfloat16, device="cuda")
for causal in (False, True):
    B[be](q, q, q, causal); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        B[be](q, q, q, causal); torch.cuda.synchronize()
    ks = sorted({e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA})
    print(be, "causal" if causal else "non-causal", [k[:110] for k in ks if "copy" not in k.lower()][:4])
PY
done
echo POST_MI350_DONE
