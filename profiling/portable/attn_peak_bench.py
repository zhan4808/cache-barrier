"""
attn_peak_bench.py: attention forward throughput as a share of spec peak and of the chip's own
best BF16 matmul, with sustained clocks logged. Same protocol on NVIDIA and AMD so the margin
post can compare time-to-peak on one metric.

Runs on CUDA (H100, B200) and ROCm (MI300X, MI325X, MI355X) with the same PyTorch code.
Backends tried, each skipped if not installed:
  NVIDIA: FA3 (flash_attn_interface, Hopper), FA4 (flash_attn.cute), flash_attn 2, torch SDPA
  AMD:    aiter.flash_attn_func (asm v3), flash_attn (ROCm CK or Triton backend), torch SDPA
Add HipKittens / MoonMath by wrapping their python entry points in BACKENDS below if built.

Protocol (FA3 paper): BF16, forward, head dim 128, hidden 2048 (16 heads), batch*seqlen = 16384,
seqlen 512..16384, causal and non-causal. Plus a saturating config: batch 16, 16 heads, 4k..16k.
FLOPs = 4*B*H*S*S*D, halved for causal.

Usage (one GPU, 5 sessions):
  for i in 1 2 3 4 5; do python attn_peak_bench.py --out runs/attn_$(hostname)_$i.json; done
Record the docker image / ROCm or CUDA version / kernel library commits in the JSON via --note.
"""
import argparse, json, os, platform, re, statistics, subprocess, threading, time
import torch

DEV = "cuda"
SPEC_BF16_DENSE_TFLOPS = {  # vendor dense BF16 tensor/matrix peak
    "H100": 989.4, "H200": 989.4, "B200": 2250.0, "B300": 2250.0,
    "MI300X": 1307.4, "MI325X": 1307.4, "MI355X": 2516.6, "MI350X": 2306.9,
}

def spec_peak():
    name = torch.cuda.get_device_properties(0).name.upper()
    for k, v in SPEC_BF16_DENSE_TFLOPS.items():
        if k in name.replace(" ", ""):
            return k, v
    gcn = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
    if "gfx942" in gcn: return "MI300X/MI325X", 1307.4
    if "gfx950" in gcn: return "MI355X", 2516.6
    return name, None

IS_ROCM = torch.version.hip is not None
# physical index of the GPU under test, so the clock logger reads the right one on multi-GPU nodes
_VIS = os.environ.get("HIP_VISIBLE_DEVICES" if IS_ROCM else "CUDA_VISIBLE_DEVICES", "0") or "0"
PHYS = _VIS.split(",")[0]

# ---------- clock logger ----------
class ClockLog:
    def __init__(self, path):
        self.path, self.stop, self.rows = path, False, []
    def _sample(self):
        try:
            if IS_ROCM:
                out = subprocess.run(["amd-smi", "metric", "--clock", "-g", PHYS], capture_output=True, text=True, timeout=5).stdout
                m = re.search(r"GFX_0.*?CLK:\s*(\d+)", out, re.S) or re.search(r"(\d+)\s*MHz", out)
            else:
                out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-i", PHYS],
                                     capture_output=True, text=True, timeout=5).stdout
                m = re.match(r"\s*(\d+)", out)
            return (int(m.group(1)) if m else None), out.strip()[:200]
        except Exception as ex:
            return None, repr(ex)[:120]
    def run(self):
        with open(self.path, "w") as f:
            while not self.stop:
                mhz, raw = self._sample()
                t = time.time(); self.rows.append((t, mhz))
                f.write(json.dumps({"t": t, "mhz": mhz, "raw": raw}) + "\n"); f.flush()
                time.sleep(0.2)
    def median_between(self, t0, t1):
        v = [m for t, m in self.rows if t0 <= t <= t1 and m]
        return statistics.median(v) if v else None

def time_ms(fn, warm=10, reps=30):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)

# ---------- GEMM ----------
def gemm_tflops(clk):
    best = {}
    for n in (4096, 8192, 16384):
        a = torch.randn(n, n, dtype=torch.bfloat16, device=DEV); b = torch.randn(n, n, dtype=torch.bfloat16, device=DEV)
        t0 = time.time(); ms = time_ms(lambda: a @ b, warm=10, reps=40); t1 = time.time()
        best[n] = {"tflops": 2 * n**3 / (ms * 1e-3) / 1e12, "ms": ms, "sclk_mhz": clk.median_between(t0, t1)}
        del a, b; torch.cuda.empty_cache()
    return best

# ---------- attention backends ----------
def make_backends():
    B = {}
    try:
        import flash_attn_interface as fa3  # FA3 Hopper
        def _fa3(q, k, v, c):
            o = fa3.flash_attn_func(q, k, v, causal=c)
            return o[0] if isinstance(o, tuple) else o
        B["fa3"] = _fa3
    except Exception: pass
    try:
        from flash_attn.cute import flash_attn_func as fa4
        B["fa4_cute"] = lambda q, k, v, c: fa4(q, k, v, causal=c)
    except Exception: pass
    try:
        import aiter
        B["aiter_fa"] = lambda q, k, v, c: aiter.flash_attn_func(q, k, v, causal=c)
    except Exception: pass
    try:
        from flash_attn import flash_attn_func as fa2
        B["flash_attn"] = lambda q, k, v, c: fa2(q, k, v, causal=c)
    except Exception: pass
    def sdpa(q, k, v, c):  # q [B,S,H,D] -> [B,H,S,D]
        return torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=c)
    B["torch_sdpa"] = sdpa
    only = os.environ.get("ATTN_BACKENDS")  # optional comma list to restrict
    if only:
        B = {k: v for k, v in B.items() if k in only.split(",")}
    return B

def attn_sweep(backends, clk, d=128):
    configs = [(16384 // s, 16, s) for s in (512, 1024, 2048, 4096, 8192, 16384)]  # FA3 protocol
    configs += [(16, 16, s) for s in (4096, 8192, 16384)]                          # saturating
    out = []
    for name, fn in backends.items():
        for (b, h, s) in configs:
            for causal in (False, True):
                try:
                    q = torch.randn(b, s, h, d, dtype=torch.bfloat16, device=DEV)
                    k = torch.randn_like(q); v = torch.randn_like(q)
                    t0 = time.time(); ms = time_ms(lambda: fn(q, k, v, causal), warm=5, reps=20); t1 = time.time()
                    flops = 4 * b * h * s * s * d * (0.5 if causal else 1.0)
                    out.append({"backend": name, "B": b, "H": h, "S": s, "D": d, "causal": causal, "ms": ms,
                                "tflops": flops / (ms * 1e-3) / 1e12, "sclk_mhz": clk.median_between(t0, t1)})
                    print(f"{name:11s} B{b:<3d} S{s:<6d} causal={causal!s:5s} {out[-1]['tflops']:8.1f} TFLOPS", flush=True)
                    del q, k, v; torch.cuda.empty_cache()
                except Exception as ex:
                    out.append({"backend": name, "B": b, "S": s, "causal": causal, "error": repr(ex)[:200]})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"runs/attn_{platform.node()}_{int(time.time())}.json")
    ap.add_argument("--note", default="", help="image, ROCm/CUDA version, kernel library commits")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    clk = ClockLog(a.out.replace(".json", "_clocks.jsonl")); th = threading.Thread(target=clk.run, daemon=True); th.start()
    chip, peak = spec_peak()
    res = {"gpu": torch.cuda.get_device_properties(0).name, "chip": chip, "spec_bf16_dense_tflops": peak,
           "rocm": torch.version.hip, "cuda": torch.version.cuda, "torch": torch.__version__,
           "host": "<redacted>", "note": a.note, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    res["gemm"] = gemm_tflops(clk)
    best_gemm = max(v["tflops"] for v in res["gemm"].values())
    res["attn"] = attn_sweep(make_backends(), clk)
    for r in res["attn"]:
        if "tflops" in r:
            r["pct_spec"] = round(100 * r["tflops"] / peak, 1) if peak else None
            r["pct_own_gemm"] = round(100 * r["tflops"] / best_gemm, 1)
    ok = [r for r in res["attn"] if "tflops" in r]
    if ok:
        top = max(ok, key=lambda r: r["tflops"])
        res["best"] = {"attn": top, "gemm_tflops": best_gemm,
                       "gemm_pct_spec": round(100 * best_gemm / peak, 1) if peak else None}
        print("BEST", json.dumps(res["best"]))
    clk.stop = True; th.join(timeout=2)
    json.dump(res, open(a.out, "w"), indent=1); print("wrote", a.out)

if __name__ == "__main__":
    main()
