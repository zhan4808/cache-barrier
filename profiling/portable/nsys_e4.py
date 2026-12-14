"""
nsys_e4.py: one E4 decode-step config from decode_floor_bench.py, replayed in a CUDA graph, for
an nsys trace with per-node graph tracing. Lets the trace measure in-graph kernel busy time and
the idle gaps between kernels, which the bench's own count_kernels (eager profiler) cannot.

    nsys profile --cuda-graph-trace=node -o runs/<tag>_e4_b1_kv1k_fused \
        python nsys_e4.py 1 1024 fused [compiled] [--attn flashinfer]

Then: nsys export --type sqlite runs/<tag>_e4_b1_kv1k_fused.nsys-rep, and
summarize_floor_runs.py reads every runs/*.sqlite it finds.
"""
import sys
import torch
import decode_floor_bench as b

args = [x for x in sys.argv[1:]]
if "--attn" in args:   # attention in the step: sdpa (default) or flashinfer (decode kernel, batch 1)
    i = args.index("--attn"); b.ATTN = args[i + 1]; del args[i:i + 2]
batch, kv, proj = int(args[0]), int(args[1]), args[2]
compiled = len(args) > 3 and args[3] == "compiled"
torch.backends.cuda.matmul.allow_tf32 = False
m = b.Llama1BDecode(batch, kv, proj == "fused")
fn = torch.compile(m.step, mode="max-autotune-no-cudagraphs") if compiled else m.step
t = b.graph_time_us(fn, n_inner=1, n_rep=20)
print(f"batch={batch} kv={kv} {proj} compiled={compiled} attn={b.ATTN} graph_us={t['median']:.1f}")
