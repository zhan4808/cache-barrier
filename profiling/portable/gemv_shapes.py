"""Cold batch-1 GEMV at Llama-3.2-1B's real projection shapes, long-window, in a CUDA/HIP graph.
Each point: a graph of 64 GEMVs rotating through copies of the weight totalling >= 3x the last-level
cache, so every GEMV reads from HBM. Reports us per GEMV and effective TB/s. Works on CUDA and ROCm.
   python gemv_shapes.py --out runs/followup2/<tag>_gemvshapes_<i>.json
Two call forms per shape: torch.mm(W, x) with x [k, 1] ("us", "TBps"), and F.linear(x, W) with
x [1, k] ("linear_us", "linear_TBps"), which is the call the E4 model and e2_long.py make.
On ROCm the last-level cache is the 256 MiB Infinity Cache (MI300X/MI325X/MI350X/MI355X), not the
4 MiB per-XCD L2 that torch reports, so the rotation covers 3x (L2 + LLC_MB), LLC_MB 256 by default on ROCm.
"""
import argparse, json, os, time, torch
import torch.nn.functional as F
SHAPES = {"qkv_fused": (3072, 2048), "o_proj": (2048, 2048), "gate_up_fused": (16384, 2048),
          "down_proj": (2048, 8192), "lm_head": (128256, 2048), "q_only": (2048, 2048), "kv_one": (512, 2048)}
L2 = torch.cuda.get_device_properties(0).L2_cache_size
LLC = int(float(os.environ.get("LLC_MB", 256 if torch.version.hip else 0)) * 2**20)
CACHE = L2 + LLC if torch.version.hip or os.environ.get("LLC_MB") else L2   # L2 plus Infinity Cache on ROCm


def window(fns, reps, iters):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns: f()
    g.replay(); torch.cuda.synchronize(); ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); g.replay(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1e3 / reps)
    ts.sort(); del g
    return ts[len(ts) // 2]


def run(n, k, reps=64, iters=20):
    wbytes = n * k * 2
    copies = max(2, -(-3 * CACHE // wbytes))
    reps = copies * max(1, -(-reps // copies))   # whole rounds of the rotation, >= 64 GEMVs
    ws = [torch.randn(n, k, dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
    x = torch.randn(k, 1, dtype=torch.bfloat16, device="cuda"); y = torch.empty(n, 1, dtype=torch.bfloat16, device="cuda")
    xr = x.reshape(1, k)
    for w in ws: torch.mm(w, x, out=y); F.linear(xr, w)
    torch.cuda.synchronize()
    us = window([lambda w=ws[i % copies]: torch.mm(w, x, out=y) for i in range(reps)], reps, iters)
    lus = window([lambda w=ws[i % copies]: F.linear(xr, w) for i in range(reps)], reps, iters)
    del ws; torch.cuda.empty_cache()
    return {"n": n, "k": k, "MB": wbytes / 2**20, "us": us, "TBps": wbytes / (us * 1e-6) / 1e12,
            "linear_us": lus, "linear_TBps": wbytes / (lus * 1e-6) / 1e12, "copies": copies, "gemvs_per_window": reps}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    res = {name: run(n, k) for name, (n, k) in SHAPES.items()}
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "hip": getattr(torch.version, "hip", None), "l2_mb": L2 / 2**20, "rotation_cache_mb": CACHE / 2**20,
            "host": "<redacted>", "time": time.time()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"meta": meta, "shapes": res}, open(a.out, "w"), indent=1)
    for k_, v in res.items():
        print(f"{k_:14s} {v['MB']:8.1f} MB  mm {v['us']:8.2f} us {v['TBps']:5.2f} TB/s  linear {v['linear_us']:8.2f} us {v['linear_TBps']:5.2f} TB/s")
