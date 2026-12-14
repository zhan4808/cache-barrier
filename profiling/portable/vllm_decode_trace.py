"""vLLM decode steps under nsys (round 3, item 5).
  run <model>: one 256-token prompt, 512 output tokens, in-process engine (VLLM_ENABLE_V1_MULTIPROCESSING=0),
               cudaProfilerStart/Stop around generate() so `nsys --capture-range=cudaProfilerApi` keeps only that
  analyze <sqlite> <out.json>: graph launches (kernels sharing a correlationId under --cuda-graph-trace=node) are the
               model forward passes; the most common kernel count is the batch-1 decode graph. Reports per decode
               step: kernels, graph span, kernel time, idle inside the graph, and the launch-to-launch interval
               (one generated token, including sampling and CPU work between graphs), plus the top kernels.
"""
import collections, json, statistics as st, sys


def run(model):
    import random, torch
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.5, enable_prefix_caching=False)
    rng = random.Random(0)
    ids = [rng.randrange(1000, 30000) for _ in range(256)]
    sp = SamplingParams(max_tokens=512, ignore_eos=True, temperature=0)
    llm.generate([{"prompt_token_ids": ids}], sp)          # warm-up outside the capture range
    torch.cuda.synchronize(); torch.cuda.profiler.start()
    out = llm.generate([{"prompt_token_ids": ids}], sp)
    torch.cuda.synchronize(); torch.cuda.profiler.stop()
    print("tokens", len(out[0].outputs[0].token_ids))


def analyze(db, dst):
    import sqlite3
    c = sqlite3.connect(db)
    names = dict(c.execute("select id, value from StringIds"))
    rows = c.execute("select correlationId, start, end, shortName, graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL "
                     "order by start").fetchall()
    g = collections.defaultdict(list)
    for cid, s, e, n, node in rows:
        if node is not None:
            g[cid].append((s, e, names.get(n, str(n))))
    reps = sorted(g.values(), key=lambda v: v[0][0])
    nk = collections.Counter(len(v) for v in reps).most_common(1)[0][0]
    dec = [v for v in reps if len(v) == nk][2:]                    # drop the first two
    starts = [v[0][0] for v in dec]
    gaps = [(b - a) / 1e3 for a, b in zip(starts, starts[1:]) if (b - a) < 50e6]
    tops = collections.Counter()
    for v in dec:
        for s, e, n in v:
            tops[n] += (e - s) / 1e3
    res = {"graph_launches": len(reps), "decode_graphs": len(dec), "kernels_per_decode_graph": nk,
           "graph_span_us": st.median([(v[-1][1] - v[0][0]) / 1e3 for v in dec]),
           "graph_kernel_us": st.median([sum(e - s for s, e, _ in v) / 1e3 for v in dec]),
           "graph_idle_us": st.median([sum(max(0, v[i + 1][0] - v[i][1]) for i in range(len(v) - 1)) / 1e3 for v in dec]),
           "launch_to_launch_us": st.median(gaps) if gaps else None,
           "non_graph_kernels_per_step": round(sum(1 for r in rows if r[4] is None) / max(1, len(dec)), 1),
           # robust to piecewise graphs (several launches per step): whole capture / 512 generated tokens, prefill included
           "per_token_wall_us": (rows[-1][2] - rows[0][1]) / 1e3 / 512,
           "per_token_kernel_us": sum(e - s for _, s, e, _, _ in rows) / 1e3 / 512,
           "top_kernels_us_per_step": [(n[:120], round(t / len(dec), 2)) for n, t in tops.most_common(12)],
           "kernel_count_histogram": collections.Counter(len(v) for v in reps).most_common(6)}
    json.dump(res, open(dst, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "top_kernels_us_per_step"}))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "analyze": lambda: analyze(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
