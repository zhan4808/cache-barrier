"""
decode_floor_bench.py: the measurements the megakernel post still needs.

Run one GPU per process, one software stack for every GPU, five separate sessions:
    for i in 1 2 3 4 5; do python decode_floor_bench.py --out runs/$(hostname)_$i.json; done

Experiments
  E1 floor    tiny bmm launch floor, graph-timed (same probe as measure_params.py), at the
              current clocks. Run once with clocks locked low and once locked high to show
              whether the floor tracks SM clock.
  E2 sweep    batch-1 bf16 GEMV over 1..256 MB of weights, graph-timed, warm and cold L2.
              Fits t = t0 + bytes/BW separately below and above L2 -> real-kernel intercept.
  E3 chain    N back-to-back tiny kernels in one graph (N = 50..1600). Slope = per-kernel
              cost inside a graph; checks the "1,450 launches x floor" arithmetic directly.
  E4 llama    Llama-3.2-1B-shaped decode step (16 layers, random bf16 weights, static KV)
              at batch 1/8/32 and KV 1k/4k, in four modes: eager, eager+graph, unfused vs
              fused projections, and torch.compile(mode="max-autotune"). Records step time,
              kernels per step, kernel busy time, and achieved weight bandwidth.
  E5 pdl      (optional, --pdl) the E3 chain written in Triton with programmatic dependent
              launch. Needs a Triton build with gdc_wait / launch_pdl; check your version.

Also log clocks in a second shell for the whole run:
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu \
               --format=csv -lms 200 > runs/clocks_$(hostname).csv
And for E4 in graph mode, take one nsys trace to count kernels inside the graph:
    nsys profile --cuda-graph-trace=node -o runs/llama_graph python decode_floor_bench.py --only llama --nsys
"""
import argparse, json, math, os, platform, statistics, subprocess, time
# count_kernels() runs torch.profiler. By default Kineto leaves CUPTI attached afterwards, and every later
# CUDA-graph replay in the process then costs about 0.6-1.3 us more per kernel (B200, torch 2.15 + CUDA 13.2:
# fused b1 E4 step 1425 -> 1800-2470 us). Before 2026-12-14 this inflated every E4 config after the first
# (b1 KV-1k unfused) and E5 when run after E4. TEARDOWN_CUPTI=1 makes Kineto detach; TEARDOWN_CUPTI=0 here
# restores the old behaviour, to reproduce it.
if os.environ.get("TEARDOWN_CUPTI") == "0":
    del os.environ["TEARDOWN_CUPTI"]
else:
    os.environ.setdefault("TEARDOWN_CUPTI", "1")
import torch
import torch.nn.functional as F

DEV = "cuda"
ATTN = "sdpa"   # --attn: "sdpa" (F.scaled_dot_product_attention) or "flashinfer" (decode kernel, batch 1 only)


def _fi_decode(q, k, v):
    import flashinfer
    return flashinfer.single_decode_with_kv_cache(q, k, v, kv_layout="HND")


# ---------- timing helpers ----------
def graph_time_us(fn, n_inner=10, n_rep=30, between=None):
    """Median per-call time of fn replayed n_inner times inside one CUDA graph."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n_inner):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n_rep):
        if between is not None:
            between()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); g.replay(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / n_inner)
    return {"median": statistics.median(ts), "p10": sorted(ts)[len(ts) // 10],
            "p90": sorted(ts)[9 * len(ts) // 10]}


def eager_time_us(fn, n_rep=200):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n_rep):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    return {"median": statistics.median(ts), "p10": sorted(ts)[len(ts) // 10],
            "p90": sorted(ts)[9 * len(ts) // 10]}


def l2_bytes():
    """Cache to flush. ROCm: the 256 MiB Infinity Cache, not the 4 MiB per-XCD L2 torch reports (LLC_MB overrides)."""
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    return l2 + int(float(os.environ.get("LLC_MB", 256 if torch.version.hip else 0)) * 2**20)


_flush = None
def flush_l2():
    """Overwrite a buffer 4x the L2 size so the next kernel starts cold."""
    global _flush
    if _flush is None:
        _flush = torch.empty(4 * l2_bytes() // 4, dtype=torch.float32, device=DEV)
    _flush.add_(1.0)


def clocks():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,clocks.max.sm,power.limit",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        return out
    except FileNotFoundError:   # ROCm
        try:
            return subprocess.run(["amd-smi", "metric", "-g", "0", "-c", "-p", "--csv"], capture_output=True,
                                  text=True).stdout.strip().splitlines()[-1]
        except Exception as ex:
            return f"unavailable: {ex}"
    except Exception as ex:
        return f"unavailable: {ex}"


def driver():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:   # ROCm
        return f"hip {torch.version.hip}"


# ---------- E1 ----------
def e1_floor():
    x = torch.randn(8, 1, 64, dtype=torch.float16, device=DEV)
    w = torch.randn(8, 64, 16, dtype=torch.float16, device=DEV)
    return {"t0_graph_us": graph_time_us(lambda: torch.bmm(x, w), n_inner=20, n_rep=50),
            "t0_eager_us": eager_time_us(lambda: torch.bmm(x, w))}


# ---------- E2 ----------
def e2_sweep():
    sizes_mb = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    k = 4096
    rows = []
    for mb in sizes_mb:
        n = max(16, int(mb * 2**20 / 2 / k))           # bf16 weight [n, k]
        w = torch.randn(n, k, dtype=torch.bfloat16, device=DEV)
        x = torch.randn(1, k, dtype=torch.bfloat16, device=DEV)
        nbytes = w.numel() * 2
        warm = graph_time_us(lambda: F.linear(x, w), n_inner=8, n_rep=30)
        cold = graph_time_us(lambda: F.linear(x, w), n_inner=1, n_rep=40, between=flush_l2)
        rows.append({"mb": nbytes / 2**20, "warm_us": warm, "cold_us": cold})
        del w; torch.cuda.empty_cache()

    def fit(pts):
        if len(pts) < 3:
            return None
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        b = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
        return {"t0_us": my - b * mx, "bw_tbs": 2**20 / b / 1e6 if b > 0 else None}

    l2_mb = l2_bytes() / 2**20
    above = [(r["mb"], r["cold_us"]["median"]) for r in rows if r["mb"] > 1.5 * l2_mb]
    below = [(r["mb"], r["cold_us"]["median"]) for r in rows if r["mb"] < 0.5 * l2_mb]
    return {"l2_mb": l2_mb, "rows": rows, "fit_above_l2_cold": fit(above), "fit_below_l2_cold": fit(below)}


# ---------- E3 ----------
def e3_chain():
    x = torch.randn(8, 1, 64, dtype=torch.float16, device=DEV)
    w = torch.randn(8, 64, 16, dtype=torch.float16, device=DEV)
    out = []
    for n in [50, 100, 200, 400, 800, 1450, 1600]:
        t = graph_time_us(lambda: torch.bmm(x, w), n_inner=n, n_rep=20)
        out.append({"n": n, "per_kernel_us": t["median"], "chain_us": t["median"] * n})
    return out


# ---------- E4 ----------
class Llama1BDecode:
    """Llama-3.2-1B decode shapes: hidden 2048, 32 q heads, 8 kv heads, head dim 64, MLP 8192, 16 layers."""
    H, NQ, NKV, D, I, L = 2048, 32, 8, 64, 8192, 16

    def __init__(self, batch, kv_len, fused):
        H, NQ, NKV, D, I = self.H, self.NQ, self.NKV, self.D, self.I
        bf = dict(dtype=torch.bfloat16, device=DEV)
        self.fused, self.B, self.T = fused, batch, kv_len
        self.layers = []
        for _ in range(self.L):
            p = {"n1": torch.ones(H, **bf), "n2": torch.ones(H, **bf),
                 "wo": torch.randn(H, NQ * D, **bf) * 0.02, "wd": torch.randn(H, I, **bf) * 0.02,
                 "kc": torch.randn(batch, NKV, kv_len, D, **bf), "vc": torch.randn(batch, NKV, kv_len, D, **bf)}
            if fused:
                p["wqkv"] = torch.randn((NQ + 2 * NKV) * D, H, **bf) * 0.02
                p["wgu"] = torch.randn(2 * I, H, **bf) * 0.02
            else:
                p["wq"] = torch.randn(NQ * D, H, **bf) * 0.02
                p["wk"] = torch.randn(NKV * D, H, **bf) * 0.02
                p["wv"] = torch.randn(NKV * D, H, **bf) * 0.02
                p["wg"] = torch.randn(I, H, **bf) * 0.02
                p["wu"] = torch.randn(I, H, **bf) * 0.02
            self.layers.append(p)
        self.x = torch.randn(batch, H, **bf)
        self.cos = torch.randn(batch, 1, 1, D // 2, **bf)
        self.sin = torch.randn(batch, 1, 1, D // 2, **bf)

    def weight_bytes(self):
        return sum(v.numel() * 2 for p in self.layers for k, v in p.items() if k.startswith("w"))

    def kv_bytes(self):
        return sum(p["kc"].numel() * 4 for p in self.layers)

    @staticmethod
    def rms(x, w):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(x.dtype) * w

    def rope(self, t):
        a, b = t[..., : self.D // 2], t[..., self.D // 2:]
        return torch.cat([a * self.cos - b * self.sin, a * self.sin + b * self.cos], dim=-1)

    def step(self):
        B, H, NQ, NKV, D, I = self.B, self.H, self.NQ, self.NKV, self.D, self.I
        x = self.x
        for p in self.layers:
            h = self.rms(x, p["n1"])
            if self.fused:
                q, k, v = F.linear(h, p["wqkv"]).split([NQ * D, NKV * D, NKV * D], dim=-1)
            else:
                q, k, v = F.linear(h, p["wq"]), F.linear(h, p["wk"]), F.linear(h, p["wv"])
            q = self.rope(q.view(B, NQ, 1, D))
            k = self.rope(k.view(B, NKV, 1, D))
            # attention over the static cache (the new k/v would be written in place in a real engine)
            p["kc"][:, :, -1:, :].copy_(k)
            p["vc"][:, :, -1:, :].copy_(v.view(B, NKV, 1, D))
            if ATTN == "flashinfer":   # FlashInfer's decode kernel (batch 1, HND cache [NKV, T, D])
                a = _fi_decode(q[0, :, 0, :], p["kc"][0], p["vc"][0])
            else:                      # torch SDPA: cuDNN or flash, which pick prefill-style kernels for q_len 1
                a = F.scaled_dot_product_attention(q, p["kc"], p["vc"], enable_gqa=True)
            x = x + F.linear(a.reshape(B, NQ * D), p["wo"])
            h = self.rms(x, p["n2"])
            if self.fused:
                g, u = F.linear(h, p["wgu"]).split([I, I], dim=-1)
            else:
                g, u = F.linear(h, p["wg"]), F.linear(h, p["wu"])
            x = x + F.linear(F.silu(g) * u, p["wd"])
        return x


def count_kernels(fn):
    """Kernels per call and summed kernel time, from the torch profiler on eager execution."""
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(); torch.cuda.synchronize()
    evs = [e for e in prof.events() if e.device_type.name == "CUDA"]
    return {"kernels": len(evs), "busy_us": sum(e.device_time for e in evs)}


E4_BATCHES, E4_KVS, E4_FUSED = [1, 8, 32], [1024, 4096], [False, True]


def e4_llama(compile_too=True):
    out = []
    for batch in E4_BATCHES:
        for kv in E4_KVS:
            for fused in E4_FUSED:
                m = Llama1BDecode(batch, kv, fused)
                rec = {"batch": batch, "kv_len": kv, "fused": fused, "attn": ATTN,
                       "weight_mb": m.weight_bytes() / 2**20, "kv_mb": m.kv_bytes() / 2**20}
                rec["eager_us"] = eager_time_us(m.step, n_rep=50)
                rec["graph_us"] = graph_time_us(m.step, n_inner=1, n_rep=50)
                rec["graph_cold_us"] = graph_time_us(m.step, n_inner=1, n_rep=30, between=flush_l2)
                rec.update(count_kernels(m.step))
                t = rec["graph_us"]["median"]
                rec["achieved_tbs"] = (m.weight_bytes() + m.kv_bytes()) / (t * 1e-6) / 1e12
                if compile_too and fused:
                    try:
                        c = torch.compile(m.step, mode="max-autotune-no-cudagraphs")
                        rec["compiled_graph_us"] = graph_time_us(c, n_inner=1, n_rep=50)
                        rec["compiled_kernels"] = count_kernels(c)
                    except Exception as ex:
                        rec["compiled_error"] = repr(ex)[:300]
                out.append(rec)
                print(json.dumps({k: v for k, v in rec.items() if k in
                                  ("batch", "kv_len", "fused", "kernels")} |
                                 {"graph_us": round(rec["graph_us"]["median"], 1),
                                  "eager_us": round(rec["eager_us"]["median"], 1),
                                  "tbs": round(rec["achieved_tbs"], 2)}), flush=True)
                del m; torch.cuda.empty_cache()
    return out


# ---------- E5 (optional, untested here) ----------
def e5_pdl():
    """Chain of tiny Triton kernels with and without programmatic dependent launch.
    Assumes triton.language.extra.cuda exposes gdc_wait / gdc_launch_dependents and that
    kernels accept launch_pdl=True. If your Triton differs, adapt or skip with no --pdl."""
    import triton, triton.language as tl
    if torch.version.hip:   # no PDL on ROCm: time the same minimal kernel chain without it
        @triton.jit
        def axpy0(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(x_ptr + offs, mask=offs < n)
            tl.store(y_ptr + offs, v * 1.0001 + 1.0, mask=offs < n)
        n = 1024
        a = torch.randn(n, device=DEV); b = torch.empty_like(a)
        def chain0(k=200):
            x, y = a, b
            for _ in range(k):
                axpy0[(1,)](x, y, n, BLOCK=1024)
                x, y = y, x
        return {"no_pdl": {"per_kernel_us": graph_time_us(chain0, n_inner=1, n_rep=20)["median"] / 200},
                "note": "ROCm: no PDL; minimal Triton kernel chain in a HIP graph"}
    from triton.language.extra.cuda import gdc_wait, gdc_launch_dependents

    @triton.jit
    def axpy(x_ptr, y_ptr, n, USE_PDL: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        if USE_PDL:
            gdc_wait()
        v = tl.load(x_ptr + offs, mask=offs < n)
        if USE_PDL:
            gdc_launch_dependents()
        tl.store(y_ptr + offs, v * 1.0001 + 1.0, mask=offs < n)

    n = 1024
    a = torch.randn(n, device=DEV); b = torch.empty_like(a)
    res = {}
    for pdl in [False, True]:
        def chain(k=200):
            x, y = a, b
            for _ in range(k):
                axpy[(1,)](x, y, n, USE_PDL=pdl, BLOCK=1024, launch_pdl=pdl)
                x, y = y, x
        t = graph_time_us(chain, n_inner=1, n_rep=20)
        res["pdl" if pdl else "no_pdl"] = {"per_kernel_us": t["median"] / 200}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"runs/{platform.node()}_{int(time.time())}.json")
    ap.add_argument("--only", choices=["floor", "sweep", "chain", "llama", "pdl"])
    ap.add_argument("--pdl", action="store_true")
    ap.add_argument("--nsys", action="store_true", help="one short graph-mode llama run for nsys")
    ap.add_argument("--nsys-fused", action="store_true", help="with --nsys: the fused-projection model")
    ap.add_argument("--attn", choices=["sdpa", "flashinfer"], default="sdpa",
                    help="attention in the E4 Llama step; flashinfer = single_decode_with_kv_cache (batch 1)")
    ap.add_argument("--e4", default=None, help="E4 subset, e.g. 'b=1;kv=1024,4096;fused=1'")
    a = ap.parse_args()
    global ATTN, E4_BATCHES, E4_KVS, E4_FUSED
    ATTN = a.attn
    if a.e4:
        kv = dict(t.split("=") for t in a.e4.split(";"))
        E4_BATCHES = [int(x) for x in kv.get("b", "1,8,32").split(",")]
        E4_KVS = [int(x) for x in kv.get("kv", "1024,4096").split(",")]
        E4_FUSED = [bool(int(x)) for x in kv.get("fused", "0,1").split(",")]
    if ATTN == "flashinfer" and E4_BATCHES != [1]:
        ap.error("--attn flashinfer supports batch 1 only (--e4 'b=1;...')")
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.nsys:
        m = Llama1BDecode(1, 1024, a.nsys_fused)
        graph_time_us(m.step, n_inner=1, n_rep=5)
        return
    prop = torch.cuda.get_device_properties(0)
    res = {"gpu": prop.name, "sms": prop.multi_processor_count, "l2_mb": prop.L2_cache_size / 2**20,
           "torch": torch.__version__, "cuda": torch.version.cuda, "attn": ATTN,
           "driver": driver(),
           "host": platform.node(), "clocks_start": clocks(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    todo = [a.only] if a.only else ["floor", "sweep", "chain", "llama"] + (["pdl"] if a.pdl else [])
    for name in todo:
        print(f"== {name}", flush=True)
        try:
            res[name] = {"floor": e1_floor, "sweep": e2_sweep, "chain": e3_chain,
                         "llama": e4_llama, "pdl": e5_pdl}[name]()
        except Exception as ex:
            res[name] = {"error": repr(ex)[:500]}
            print(res[name], flush=True)
    res["clocks_end"] = clocks()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
