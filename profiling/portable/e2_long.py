"""
e2_long.py: E2 (GEMV time vs weight size) with a long timing window, plus pure-read HBM bandwidth.

Why: decode_floor_bench.py times each cold E2 point as ONE kernel between two CUDA events. On B200
the event timer ticks in 2.048 us steps, so single-kernel times of 5-15 us are quantized and the
fitted 5.04 TB/s may be an artifact. Here every number comes from a window of hundreds of kernels.

Cold GEMV: one CUDA graph runs K GEMVs that rotate through R distinct weight copies, with
R * size >= 3 x L2, so each GEMV reads its weight from HBM (the copy it reads was evicted by the
R-1 copies read since). Window = K kernels, per-kernel time = window / K.
Warm GEMV: the same weight K times in one graph (L2-resident when it fits).
Pure read: a Triton kernel that streams a buffer and writes one float per program, at 1-4 GiB,
and the differential slope between sizes (removes the fixed per-launch cost).

    python e2_long.py --out runs/<tag>_e2long_<i>.json
"""
import os, argparse, json, math, statistics, time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

DEV = "cuda"


def graph_window_us(fns, n_rep=20):
    """Median wall time (us) of one graph replay that runs every fn in fns once, in order."""
    for f in fns[:3]:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n_rep):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); g.replay(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    return statistics.median(ts), min(ts), max(ts)


def fit(pts):
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
    return {"t0_us": my - b * mx, "bw_tbs": 2**20 / b / 1e6 if b > 0 else None, "n": len(pts)}


def e2_long():
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    l2_mb = l2 / 2**20
    # ROCm: torch reports the 4 MiB per-XCD L2, but reads also allocate in the 256 MiB Infinity Cache,
    # so the rotation must exceed L2 + that or "cold" GEMVs are served from it. LLC_MB overrides.
    llc = int(float(os.environ.get("LLC_MB", 256 if torch.version.hip else 0)) * 2**20)
    cache = l2 + llc
    k = 4096
    rows = []
    for mb in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]:
        n = max(16, int(mb * 2**20 / 2 / k))
        nbytes = n * k * 2
        R = max(2, math.ceil(3 * cache / nbytes))
        ws = [torch.randn(n, k, dtype=torch.bfloat16, device=DEV) for _ in range(R)]
        x = torch.randn(1, k, dtype=torch.bfloat16, device=DEV)
        K = R * max(1, math.ceil(64 / R))            # >= 64 kernels, whole rounds of the rotation
        cold_fns = [(lambda w=ws[i % R]: F.linear(x, w)) for i in range(K)]
        warm_fns = [(lambda w=ws[0]: F.linear(x, w)) for _ in range(K)]
        cm, cmin, cmax = graph_window_us(cold_fns)
        wm, _, _ = graph_window_us(warm_fns)
        rows.append({"mb": nbytes / 2**20, "copies": R, "kernels": K,
                     "cold_window_us": cm, "cold_us": cm / K, "cold_min_us": cmin / K, "cold_max_us": cmax / K,
                     "warm_us": wm / K, "cold_tbs": nbytes / (cm / K * 1e-6) / 1e12})
        print(f"{nbytes/2**20:7.1f} MB  R={R:4d} K={K:4d}  cold {cm/K:8.2f} us ({rows[-1]['cold_tbs']:.2f} TB/s)  warm {wm/K:8.2f} us", flush=True)
        del ws; torch.cuda.empty_cache()
    above = [(r["mb"], r["cold_us"]) for r in rows if r["mb"] > 1.5 * l2_mb]
    below = [(r["mb"], r["cold_us"]) for r in rows if r["mb"] < 0.5 * l2_mb]
    return {"l2_mb": l2_mb, "rotation_cache_mb": cache / 2**20, "rows": rows, "fit_above_l2_cold": fit(above), "fit_below_l2_cold": fit(below),
            "fit_all_cold": fit([(r["mb"], r["cold_us"]) for r in rows])}


@triton.jit
def _read_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK * ITERS
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def pure_read():
    rows = []
    BLOCK, ITERS = 4096, 8
    for gib in [0.5, 1, 2, 4]:
        n = int(gib * 2**30 / 2)
        x = torch.randn(n, dtype=torch.bfloat16, device=DEV)
        grid = (triton.cdiv(n, BLOCK * ITERS),)
        out = torch.empty(grid[0], dtype=torch.float32, device=DEV)
        f = lambda: _read_kernel[grid](x, out, n, BLOCK=BLOCK, ITERS=ITERS)
        m, _, _ = graph_window_us([f] * 10)
        us = m / 10
        sm = None
        try:
            sm_m, _, _ = graph_window_us([lambda: x.sum()] * 10); sm = sm_m / 10
        except Exception:
            pass
        rows.append({"gib": gib, "bytes": n * 2, "triton_us": us, "triton_tbs": n * 2 / (us * 1e-6) / 1e12,
                     "torch_sum_us": sm, "torch_sum_tbs": (n * 2 / (sm * 1e-6) / 1e12) if sm else None})
        print(f"read {gib} GiB: triton {rows[-1]['triton_tbs']:.3f} TB/s  torch.sum {rows[-1]['torch_sum_tbs'] or 0:.3f} TB/s", flush=True)
        del x, out; torch.cuda.empty_cache()
    # differential slope between the largest and smallest size removes the fixed launch/tail cost
    a, b = rows[0], rows[-1]
    diff = (b["bytes"] - a["bytes"]) / ((b["triton_us"] - a["triton_us"]) * 1e-6) / 1e12
    return {"rows": rows, "diff_triton_tbs": diff, "best_triton_tbs": max(r["triton_tbs"] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = torch.cuda.get_device_properties(0)
    res = {"gpu": p.name, "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
           "host": "<redacted>", "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    res["pure_read"] = pure_read()
    res["e2_long"] = e2_long()
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
