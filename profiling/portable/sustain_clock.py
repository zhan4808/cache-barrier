"""
sustain_clock.py: sustained SM / GFX clock under 30 s of back-to-back BF16 GEMM, then 30 s of
attention, with the same clock logger as attn_peak_bench.py. The per-row clocks in
attn_peak_bench.py come from windows under a second, which amd-smi (about 3 samples a second)
barely covers; this gives each chip one clean sustained number.

    python sustain_clock.py --out runs/<tag>_sustain.json [--backend aiter_fa|fa3|fa4_cute|torch_sdpa]
"""
import argparse, json, statistics, threading, time
import torch
import attn_peak_bench as A


def run_for(fn, secs, flops_per_call):
    fn(); torch.cuda.synchronize()
    n, t0 = 0, time.time()
    while time.time() - t0 < secs:
        for _ in range(10):
            fn()
        torch.cuda.synchronize(); n += 10
    dt = time.time() - t0
    return t0, t0 + dt, n * flops_per_call / dt / 1e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--secs", type=float, default=30)
    a = ap.parse_args()
    clk = A.ClockLog(a.out.replace(".json", "_clocks.jsonl"))
    th = threading.Thread(target=clk.run, daemon=True); th.start()
    time.sleep(1)
    chip, peak = A.spec_peak()
    res = {"gpu": torch.cuda.get_device_properties(0).name, "chip": chip, "spec_bf16_dense_tflops": peak,
           "torch": torch.__version__, "host": "<redacted>"}
    n = 8192
    x = torch.randn(n, n, dtype=torch.bfloat16, device="cuda"); y = torch.randn_like(x)
    t0, t1, tf = run_for(lambda: x @ y, a.secs, 2 * n**3)
    v = [m for t, m in clk.rows if t0 + 2 <= t <= t1 and m]
    res["gemm"] = {"tflops": tf, "clk_median_mhz": statistics.median(v) if v else None,
                   "clk_p10_mhz": sorted(v)[len(v) // 10] if v else None, "samples": len(v)}
    del x, y; torch.cuda.empty_cache()
    B = A.make_backends()
    name = a.backend or next((k for k in ("aiter_fa", "fa3", "fa4_cute", "flash_attn") if k in B), "torch_sdpa")
    b, h, s, d = 16, 16, 8192, 128
    q = torch.randn(b, s, h, d, dtype=torch.bfloat16, device="cuda"); k = torch.randn_like(q); vv = torch.randn_like(q)
    t0, t1, tf = run_for(lambda: B[name](q, k, vv, False), a.secs, 4 * b * h * s * s * d)
    v = [m for t, m in clk.rows if t0 + 2 <= t <= t1 and m]
    res["attn"] = {"backend": name, "B": b, "H": h, "S": s, "D": d, "causal": False, "tflops": tf,
                   "clk_median_mhz": statistics.median(v) if v else None,
                   "clk_p10_mhz": sorted(v)[len(v) // 10] if v else None, "samples": len(v)}
    clk.stop = True; th.join(timeout=2)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
