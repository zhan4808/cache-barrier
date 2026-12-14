"""
nsys_e4.py: one E4 decode-step config from decode_floor_bench.py, replayed in a CUDA graph, for
an nsys trace with per-node graph tracing. Lets the trace measure in-graph kernel busy time and
the idle gaps between kernels, which the bench's own count_kernels (eager profiler) cannot.

    nsys profile --cuda-graph-trace=node -o runs/<tag>_e4_b1_kv1k_fused \
        python nsys_e4.py 1 1024 fused [compiled]

Then: nsys export --type sqlite runs/<tag>_e4_b1_kv1k_fused.nsys-rep, and
summarize_floor_runs.py reads every runs/*.sqlite it finds.
"""
import sys
import torch
import decode_floor_bench as b

batch, kv, proj = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
compiled = len(sys.argv) > 4 and sys.argv[4] == "compiled"
torch.backends.cuda.matmul.allow_tf32 = False
m = b.Llama1BDecode(batch, kv, proj == "fused")
fn = torch.compile(m.step, mode="max-autotune-no-cudagraphs") if compiled else m.step
t = b.graph_time_us(fn, n_inner=1, n_rep=20)
print(f"batch={batch} kv={kv} {proj} compiled={compiled} graph_us={t['median']:.1f}")
