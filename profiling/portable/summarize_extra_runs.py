"""
summarize_extra_runs.py: tables for the December 2026 follow-up runs, written to runs/EXTRA_SUMMARY.md
and runs/extra_summary.json.

  attn_<tag>_<i>.json, attn_<tag>_fa3_<i>.json   attn_peak_bench.py (attention share of peak)
  <tag>_e2long_<i>.json                          e2_long.py (long-window E2, pure-read bandwidth)
  gptoss/<tag>_in<I>_out<O>_c<C>.json            vllm bench serve (gpt-oss-20b, per-user speed sweep)
  megakernel/*.json                              megakernel and PDL comparisons, when present
"""
import glob, json, os, re, statistics
from collections import defaultdict

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def sd(v):
    v = [x for x in v if x is not None]
    return statistics.stdev(v) if len(v) > 1 else 0.0


def f(x, p=1):
    return "–" if x is None else f"{x:.{p}f}"


def attn():
    by_tag = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(D, "attn_*.json"))):
        m = re.match(r"attn_(.+?)(?:_fa3)?_(\d+)\.json$", os.path.basename(p))
        if not m:
            continue
        by_tag[m.group(1)].append(json.load(open(p)))
    out, md = {}, []
    for tag, runs in by_tag.items():
        chip, peak = runs[0]["chip"], runs[0]["spec_bf16_dense_tflops"]
        gemm = [max(v["tflops"] for v in r["gemm"].values()) for r in runs if r.get("gemm")]
        gemm_clk = [r["gemm"]["8192"]["sclk_mhz"] if "8192" in r["gemm"] else None for r in runs]
        g = med(gemm)
        cells = defaultdict(list)
        for r in runs:
            for a in r["attn"]:
                if "tflops" in a:
                    cells[(a["backend"], a["B"], a["S"], a["causal"])].append((a["tflops"], a.get("sclk_mhz")))
        rows = []
        for (be, b, s, c), v in cells.items():
            t = med([x[0] for x in v])
            rows.append({"backend": be, "B": b, "S": s, "causal": c, "tflops": t, "sd": sd([x[0] for x in v]),
                         "n": len(v), "sclk": med([x[1] for x in v]),
                         "pct_spec": 100 * t / peak if peak else None, "pct_gemm": 100 * t / g if g else None})
        best = {}
        for r in rows:
            k = (r["backend"], r["causal"])
            if k not in best or r["tflops"] > best[k]["tflops"]:
                best[k] = r
        out[tag] = {"chip": chip, "gpu": runs[0]["gpu"], "spec": peak, "gemm_tflops": g, "gemm_sd": sd(gemm),
                    "gemm_pct_spec": 100 * g / peak if peak and g else None, "gemm_sclk": med(gemm_clk),
                    "sessions": len(runs), "stack": [r.get("torch") for r in runs][0],
                    "best": [best[k] for k in sorted(best)], "rows": sorted(rows, key=lambda r: (r["backend"], r["causal"], r["B"], r["S"]))}
        md.append(f"### {tag}: {runs[0]['gpu']} (spec dense BF16 {peak} TFLOPS)\n")
        md.append(f"Best BF16 GEMM (median of {len(gemm)} processes): {f(g)} ± {f(sd(gemm))} TFLOPS = "
                  f"{f(out[tag]['gemm_pct_spec'])}% of spec, SM clock {f(med(gemm_clk),0)} MHz\n")
        md.append("| backend | causal | best config | TFLOPS | % of spec | % of own GEMM | SM MHz | n |")
        md.append("|---|---|---|---|---|---|---|---|")
        for r in out[tag]["best"]:
            md.append(f"| {r['backend']} | {r['causal']} | B{r['B']} S{r['S']} | {f(r['tflops'])} ± {f(r['sd'])} | "
                      f"{f(r['pct_spec'])} | {f(r['pct_gemm'])} | {f(r['sclk'],0)} | {r['n']} |")
        md.append("")
    return out, md


def sustain():
    by_tag = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(D, "*_sustain_*.json"))):
        by_tag[re.sub(r"_sustain_\d+\.json$", "", os.path.basename(p))].append(json.load(open(p)))
    out, md = {}, []
    if not by_tag:
        return out, md
    md.append("30 s of back-to-back BF16 GEMM (8192³), then 30 s of attention (B16 H16 S8192 D128, non-causal, best "
              "backend installed); clock = median over each window after its first 2 s. Medians over processes.\n")
    md.append("| node | GPU | spec TFLOPS | sustained GEMM TFLOPS (% spec) | clock under GEMM MHz | attention backend | "
              "sustained attention TFLOPS (% spec) | clock under attention MHz | n |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for tag, runs in by_tag.items():
        peak = runs[0]["spec_bf16_dense_tflops"]
        g = med([r["gemm"]["tflops"] for r in runs]); gc = med([r["gemm"]["clk_median_mhz"] for r in runs])
        a = med([r["attn"]["tflops"] for r in runs]); ac = med([r["attn"]["clk_median_mhz"] for r in runs])
        out[tag] = {"gpu": runs[0]["gpu"], "gemm_tflops": g, "gemm_mhz": gc, "attn_backend": runs[0]["attn"]["backend"],
                    "attn_tflops": a, "attn_mhz": ac, "n": len(runs)}
        md.append(f"| {tag} | {runs[0]['gpu']} | {peak} | {f(g)} ({f(100 * g / peak)}%) | {f(gc, 0)} | {runs[0]['attn']['backend']} | "
                  f"{f(a)} ({f(100 * a / peak)}%) | {f(ac, 0)} | {len(runs)} |")
    md.append("")
    return out, md


def e2long():
    by_tag = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(D, "*_e2long_*.json"))):
        by_tag[re.sub(r"_e2long_\d+\.json$", "", os.path.basename(p))].append(json.load(open(p)))
    out, md = {}, []
    if not by_tag:
        return out, md
    md.append("| node | GPU | pure read, Triton (best) | pure read, Triton (differential) | torch.sum (best) | "
              "cold GEMV fit above 1.5×L2: t0 / BW | below 0.5×L2: t0 / BW | n |")
    md.append("|---|---|---|---|---|---|---|---|")
    for tag, runs in by_tag.items():
        pr = [r["pure_read"] for r in runs]
        best = med([p["best_triton_tbs"] for p in pr]); diff = med([p["diff_triton_tbs"] for p in pr])
        tsum = med([max((x["torch_sum_tbs"] or 0) for x in p["rows"]) for p in pr])
        fa = [r["e2_long"]["fit_above_l2_cold"] for r in runs if r["e2_long"]["fit_above_l2_cold"]]
        fb = [r["e2_long"]["fit_below_l2_cold"] for r in runs if r["e2_long"]["fit_below_l2_cold"]]
        rec = {"gpu": runs[0]["gpu"], "n": len(runs), "read_best_tbs": best, "read_diff_tbs": diff, "torch_sum_tbs": tsum,
               "above_t0_us": med([x["t0_us"] for x in fa]), "above_bw_tbs": med([x["bw_tbs"] for x in fa]),
               "below_t0_us": med([x["t0_us"] for x in fb]), "below_bw_tbs": med([x["bw_tbs"] for x in fb])}
        # per-size cold GEMV, median over processes
        sizes = defaultdict(list)
        for r in runs:
            for row in r["e2_long"]["rows"]:
                sizes[round(row["mb"], 1)].append(row["cold_us"])
        rec["cold_us_by_mb"] = {k: med(v) for k, v in sorted(sizes.items())}
        out[tag] = rec
        md.append(f"| {tag} | {rec['gpu']} | {f(best,3)} TB/s | {f(diff,3)} TB/s | {f(tsum,3)} TB/s | "
                  f"{f(rec['above_t0_us'],2)} µs / {f(rec['above_bw_tbs'],2)} TB/s | "
                  f"{f(rec['below_t0_us'],2)} µs / {f(rec['below_bw_tbs'],2)} TB/s | {len(runs)} |")
    md.append("")
    md.append("Cold GEMV time by weight size (µs, median over processes; each point is a window of ≥64 kernels):\n")
    tags = list(out)
    allmb = sorted({mb for t in tags for mb in out[t]["cold_us_by_mb"]})
    md.append("| MB | " + " | ".join(tags) + " |")
    md.append("|---|" + "---|" * len(tags))
    for mb in allmb:
        md.append(f"| {mb} | " + " | ".join(f(out[t]["cold_us_by_mb"].get(mb), 2) for t in tags) + " |")
    md.append("")
    return out, md


def gptoss():
    pts = defaultdict(list)
    for p in glob.glob(os.path.join(D, "gptoss", "*_in*_out*_c*.json")):
        m = re.match(r"(.+)_in(\d+)_out(\d+)_c(\d+)\.json$", os.path.basename(p))
        d = json.load(open(p))
        if not d.get("median_tpot_ms"):
            continue
        pts[(m.group(1), int(m.group(2)), int(m.group(3)))].append({
            "c": int(m.group(4)), "per_user": 1000 / d["median_tpot_ms"],
            "per_user_e2e": d["total_output_tokens"] / d["completed"] / (d["median_e2el_ms"] / 1000) if d.get("median_e2el_ms") else None,
            "out_tps": d["output_throughput"], "total_tps": d.get("total_token_throughput"),
            "ttft_ms": d.get("median_ttft_ms"), "tpot_ms": d["median_tpot_ms"]})
    out, md = {}, []
    if not pts:
        return out, md
    for key, v in sorted(pts.items()):
        v.sort(key=lambda x: x["c"])
        tag, i, o = key
        res = {"sweep": v}
        for target in (50, 100):
            # interpolate GPU output throughput where per-user speed crosses the target
            val = None
            for a, b in zip(v, v[1:]):
                if a["per_user"] >= target >= b["per_user"]:
                    w = (a["per_user"] - target) / (a["per_user"] - b["per_user"])
                    val = {"out_tps": a["out_tps"] + w * (b["out_tps"] - a["out_tps"]),
                           "total_tps": (a["total_tps"] + w * (b["total_tps"] - a["total_tps"])) if a["total_tps"] else None,
                           "concurrency": a["c"] + w * (b["c"] - a["c"])}
                    break
            if val is None and v and v[-1]["per_user"] >= target:
                val = {"out_tps": v[-1]["out_tps"], "total_tps": v[-1]["total_tps"], "concurrency": v[-1]["c"], "note": "sweep ended above target"}
            res[f"at_{target}"] = val
        out[f"{tag}_in{i}_out{o}"] = res
        md.append(f"### {tag}: input {i}, output {o} ({i/o:.0f}:1)\n")
        md.append("| concurrency | per-user tok/s (1/TPOT) | output tok/s per GPU | total tok/s per GPU | median TTFT ms |")
        md.append("|---|---|---|---|---|")
        for x in v:
            md.append(f"| {x['c']} | {f(x['per_user'])} | {f(x['out_tps'],0)} | {f(x['total_tps'],0)} | {f(x['ttft_ms'],0)} |")
        for target in (50, 100):
            r = res[f"at_{target}"]
            md.append(f"\nAt {target} tok/s per user: " + (f"{f(r['out_tps'],0)} output tok/s per GPU, {f(r['total_tps'],0)} total tok/s per GPU (concurrency ≈ {f(r['concurrency'],0)})" if r else "not reached"))
        md.append("")
    return out, md


def main():
    summ, md = {}, ["# Follow-up runs (2026-12): attention share of peak, long-window E2, gpt-oss-20b\n",
                    "Generated by summarize_extra_runs.py from the files in this folder. See README.md for provenance.\n"]
    a, amd = attn(); summ["attn"] = a
    if amd:
        md += ["## Attention forward vs spec peak and own GEMM (attn_peak_bench.py)\n"] + amd
    su, smd = sustain(); summ["sustain"] = su
    if smd:
        md += ["## Sustained clocks under load (sustain_clock.py)\n"] + smd
    e, emd = e2long(); summ["e2long"] = e
    if emd:
        md += ["## Pure-read bandwidth and long-window E2 (e2_long.py)\n"] + emd
    g, gmd = gptoss(); summ["gptoss"] = g
    if gmd:
        md += ["## gpt-oss-20b on vLLM, per-user speed vs GPU throughput\n"] + gmd
    mk = os.path.join(D, "megakernel", "SUMMARY.md")
    if os.path.exists(mk):
        md += ["## Megakernels and PDL\n", open(mk).read()]
    open(os.path.join(D, "EXTRA_SUMMARY.md"), "w").write("\n".join(md) + "\n")
    json.dump(summ, open(os.path.join(D, "extra_summary.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
