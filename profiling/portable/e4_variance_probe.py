"""Why is the fused-QKV E4 step slow (1.9-2.5 ms) in fresh `decode_floor_bench.py --only llama` processes
on B200 and H100, when the same config alone in a fresh process (nsys_e4.py: 1.54 ms on B200) and inside
a full E1-E5 session (1.59 ms) is fast? Clocks were at max and power under 460 W throughout.
Each mode rebuilds a different allocation history before the fused batch-1 KV-1k model is built:
  alone           the fused model only (as nsys_e4.py)
  after_unfused   as e4_llama under --only llama: the unfused model is built, timed eager, graph and
                  graph-cold (which allocates the 4x-L2 flush buffer), profiled, freed; then the fused one
  after_unfused_noflush   the same without the graph-cold pass, so no flush buffer exists
  flush_first     the flush buffer first (as E2 does in a full session), then after_unfused
  profile_first   torch.profiler on one tiny eager op, then the fused model alone
  (PROBE_NO_PROFILE=1 skips every torch.profiler use, including after_unfused's count_kernels)
Then: graph time of the fused step (as decode_floor_bench), per-kernel time from 5 profiled eager steps,
and the 4 KiB/2 MiB offsets of the layer-0 weights.
    python e4_variance_probe.py --mode after_unfused --out runs/followup2/<tag>_e4probe_<mode>_<i>.json
"""
import argparse, json, os, statistics, time, torch
from torch.profiler import profile, ProfilerActivity
import decode_floor_bench as D

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="alone", choices=["alone", "after_unfused", "after_unfused_noflush", "flush_first", "unfused", "profile_first"])
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
if a.mode == "flush_first":
    D.flush_l2()
if a.mode == "profile_first":   # torch profiler on one tiny eager op, nothing else, before the fused model
    _x = torch.randn(64, device="cuda"); D.count_kernels(lambda: _x.add_(1))
pre = None
if a.mode in ("after_unfused", "after_unfused_noflush", "flush_first"):
    u = D.Llama1BDecode(1, 1024, False)
    pre = {"eager_us": D.eager_time_us(u.step, n_rep=50)["median"], "graph_us": D.graph_time_us(u.step, n_inner=1, n_rep=50)["median"]}
    if a.mode != "after_unfused_noflush":
        pre["graph_cold_us"] = D.graph_time_us(u.step, n_inner=1, n_rep=30, between=D.flush_l2)["median"]
    if not os.environ.get("PROBE_NO_PROFILE"):   # set under nsys: torch's profiler and nsys both want CUPTI
        D.count_kernels(u.step)
    del u; torch.cuda.empty_cache()
m = D.Llama1BDecode(1, 1024, a.mode != "unfused")
eager = D.eager_time_us(m.step, n_rep=50)
t0 = time.time(); t = D.graph_time_us(m.step, n_inner=1, n_rep=50); t1 = time.time()
for _ in range(3): m.step()
torch.cuda.synchronize()
by = {}
if not os.environ.get("PROBE_NO_PROFILE"):
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5): m.step()
        torch.cuda.synchronize()
    for e in p.events():
        if str(e.device_type).endswith("CUDA"):
            by.setdefault(e.name, []).append(e.device_time)
kern = sorted(({"name": k[:160], "per_step_us": sum(v) / 5, "calls_per_step": len(v) / 5,
                "median_us": statistics.median(v)} for k, v in by.items()), key=lambda r: -r["per_step_us"])
l0 = m.layers[0]
ptrs = {k: {"mod_4k": v.data_ptr() % 4096, "mod_2m": v.data_ptr() % (2 << 20), "mb": v.numel() * 2 / 2**20}
        for k, v in l0.items() if torch.is_tensor(v)}
res = {"mode": a.mode, "fused": a.mode != "unfused", "pre": pre, "eager_us": eager, "graph_us": t,
       "graph_window_unix": [t0, t1], "eager_kernel_us_per_step": sum(r["per_step_us"] for r in kern) if kern else None,
       "kernels": kern[:30], "layer0_ptrs": ptrs, "clocks_after": D.clocks(),
       "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "host": "<redacted>"}
json.dump(res, open(a.out, "w"), indent=1)
print(f"{a.mode}: graph {t['median']:.0f} us, eager kernel sum {res['eager_kernel_us_per_step']} us/step")
for r in kern[:8]: print(f"  {r['per_step_us']:8.1f} us  x{r['calls_per_step']:g}  {r['name'][:100]}")
