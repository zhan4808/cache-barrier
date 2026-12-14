"""Cold batch-1 GEMV at Llama-3.2-1B's four projection sizes: cuBLAS (torch.mm, F.linear) against a Triton GEMV
with more bytes in flight (row blocks x K tiles, software-pipelined loads, optional split-K), each in a CUDA graph
rotating through weight copies that total >= 3x L2, as in gemv_shapes.py.
   python gemv_splitk.py --out runs/round3/<tag>_gemvsplitk_<i>.json

Question: on the 8-12 MB shapes, is the B200's GEMV speedup over the H100 (about 1.4-1.6x with cuBLAS, against 2.04x
for pure HBM reads) a library choice, or does a kernel with more loads in flight not get much closer to 2x either?

Triton kernel: program (n-block, k-split) loads BLOCK_N rows x K/SPLIT_K columns in BLOCK_K tiles, fp32 accumulate.
SPLIT_K = 1 stores bf16 y. SPLIT_K > 1 atomically adds into an fp32 y and zeroes the other half of a ping-pong pair
for the next GEMV, so there is no extra memset or reduction kernel (the consumer would read fp32 y). Every config is
checked against torch.mm once, then timed; the best per shape is reported along with the whole sweep.
"""
import argparse, itertools, json, os, time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

SHAPES = {"o_proj": (2048, 2048), "qkv_fused": (3072, 2048), "down_proj": (2048, 8192), "gate_up_fused": (16384, 2048)}
L2 = torch.cuda.get_device_properties(0).L2_cache_size


@triton.jit
def gemv_kernel(W, X, Y, YNEXT, N, K, SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_per = K // SPLIT_K
    k0 = pid_k * k_per
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for kk in range(0, k_per, BLOCK_K):
        rk = k0 + kk + tl.arange(0, BLOCK_K)
        w = tl.load(W + rn[:, None] * K + rk[None, :])
        x = tl.load(X + rk)
        acc += w.to(tl.float32) * x.to(tl.float32)[None, :]
    y = tl.sum(acc, axis=1)
    if SPLIT_K == 1:
        tl.store(Y + rn, y.to(tl.bfloat16))
    else:
        tl.atomic_add(Y + rn, y)
        if pid_k == 0:
            tl.store(YNEXT + rn, tl.zeros((BLOCK_N,), dtype=tl.float32))


def configs(n, k):
    for sk, bn, bk, nw, ns in itertools.product([1, 2, 4, 8], [4, 8, 16, 32], [256, 512], [4, 8], [2, 3, 4]):
        if n % bn or (k // sk) % bk or k % sk:
            continue
        yield {"split_k": sk, "block_n": bn, "block_k": bk, "num_warps": nw, "num_stages": ns}


def window(fns, reps, iters=20):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns: f()
    g.replay(); torch.cuda.synchronize(); ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); g.replay(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1e3 / reps)
    ts.sort(); del g
    return ts[len(ts) // 2]


def run(n, k, reps=64):
    wbytes = n * k * 2
    copies = max(2, -(-3 * L2 // wbytes))
    reps = copies * max(1, -(-reps // copies))
    reps += reps % 2                                    # even, so the split-K ping-pong pairs up across replays
    ws = [torch.randn(n, k, dtype=torch.bfloat16, device="cuda") for _ in range(copies)]
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda")
    xc, xr = x.view(k, 1), x.view(1, k)
    yb = torch.empty(n, 1, dtype=torch.bfloat16, device="cuda")
    yf = [torch.zeros(n, dtype=torch.float32, device="cuda") for _ in range(2)]
    ybf = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    ref = (ws[0].float() @ x.float())
    out = {"n": n, "k": k, "MB": wbytes / 2**20, "copies": copies, "gemvs_per_window": reps}
    out["cublas_mm_us"] = window([lambda w=ws[i % copies]: torch.mm(w, xc, out=yb) for i in range(reps)], reps)
    out["cublas_linear_us"] = window([lambda w=ws[i % copies]: F.linear(xr, w) for i in range(reps)], reps)
    sweep = []
    for c in configs(n, k):
        sk, bn, bk = c["split_k"], c["block_n"], c["block_k"]
        grid = (n // bn, sk)
        kw = dict(SPLIT_K=sk, BLOCK_N=bn, BLOCK_K=bk, num_warps=c["num_warps"], num_stages=c["num_stages"])
        def launch(w, i):
            if sk == 1:
                gemv_kernel[grid](w, x, ybf, ybf, n, k, **kw)
            else:
                gemv_kernel[grid](w, x, yf[i % 2], yf[(i + 1) % 2], n, k, **kw)
        try:
            yf[0].zero_(); yf[1].zero_()
            launch(ws[0], 0); torch.cuda.synchronize()
            got = (ybf if sk == 1 else yf[0]).float()
            err = ((got - ref).abs().max() / ref.abs().max()).item()
            if err > 2e-2:
                sweep.append(c | {"error": f"mismatch {err:.3g}"}); continue
            yf[0].zero_(); yf[1].zero_()
            us = window([lambda i=i: launch(ws[i % copies], i) for i in range(reps)], reps)
            sweep.append(c | {"us": us, "TBps": wbytes / (us * 1e-6) / 1e12})
        except Exception as ex:
            sweep.append(c | {"error": repr(ex)[:200]})
    ok = [r for r in sweep if "us" in r]
    out["best"] = min(ok, key=lambda r: r["us"]) if ok else None
    out["best_split_k1"] = min((r for r in ok if r["split_k"] == 1), key=lambda r: r["us"], default=None)
    out["sweep"] = sweep
    for key in ("cublas_mm_us", "cublas_linear_us"):
        out[key.replace("_us", "_TBps")] = wbytes / (out[key] * 1e-6) / 1e12
    del ws; torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    res = {}
    for name, (n, k) in SHAPES.items():
        res[name] = r = run(n, k)
        b = r["best"] or {}
        print(f"{name:14s} {r['MB']:5.1f} MB  cuBLAS mm {r['cublas_mm_us']:6.2f} us  linear {r['cublas_linear_us']:6.2f} us  "
              f"triton best {b.get('us', float('nan')):6.2f} us {b.get('TBps', 0):4.2f} TB/s  "
              f"{ {k_: b.get(k_) for k_ in ('split_k', 'block_n', 'block_k', 'num_warps', 'num_stages')} }", flush=True)
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "triton": triton.__version__, "l2_mb": L2 / 2**20, "host": "<redacted>", "time": time.time()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"meta": meta, "shapes": res}, open(a.out, "w"), indent=1)
