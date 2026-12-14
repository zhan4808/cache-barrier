"""
summarize_round3.py: tables for the third follow-up round (round-3 brief, 2026-12-14), written to runs/round3/SUMMARY.md
and runs/round3/summary.json. Reads runs/round3/ (or argv[1]); compares with runs/followup2/ and runs/gptoss_v2/.

  gptoss/<tag>_chat_<server>_<data>_<t0|tdef>_c<C>_s<K>.json  item 1, gptoss_vllm_bench_v2.sh chat
  gptoss/<tag>_base_hic_in3072_out1024_c<C>_s<K>.json         item 2, gptoss_vllm_bench_v2.sh hic
  <tag>_E4_<sdpa|flashinfer>_<i>.json, kernsum/, <tag>_kernsum.log, <tag>_gemvsplitk_<i>.json   item 3
  <tag>_sustain_<backend>_<i>.json (+ _clocks.jsonl), <tag>_E5_<i>.json, clocks_<tag>.csv        item 4 (AMD)
  engine/<tag>_<vllm|sglang>_c1_s<K>.json, engine/<tag>_vllm_decode_trace.json                  item 5
"""
import csv, glob, json, os, re, statistics as st, sys
from collections import defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "round3")
G = os.path.join(D, "gptoss")
F2, G2 = os.path.join(RUNS, "followup2"), os.path.join(RUNS, "gptoss_v2")
CHIP = {"b200r3": "B200", "h100r3": "H100 SXM", "h100r3b": "H100 SXM", "mi350x3": "MI350X", "mi355x3": "MI355X"}
R2TAG = {"b200r3": "b200rp2", "h100r3": "h100v2", "h100r3b": "h100v2"}
HBM = 6.61 / 3.23          # round-1 pure-read bandwidth, B200 / H100 SXM (runs/EXTRA_SUMMARY.md)
STEP_MIB = 2363            # Llama-3.2-1B bf16 bytes read per decode step with the LM head (megakernel/SUMMARY.md)


def rng(v, p=0):
    v = [x for x in v if x is not None]
    if not v:
        return "–"
    return f"{st.mean(v):.{p}f} [{min(v):.{p}f}–{max(v):.{p}f}]" if len(v) > 1 else f"{v[0]:.{p}f}"


def mean(v):
    v = [x for x in v if x is not None]
    return st.mean(v) if v else None


def f(x, p=1):
    return "–" if x is None else f"{x:.{p}f}"


def jl(pat, root=D):
    return [(p, json.load(open(p))) for p in sorted(glob.glob(os.path.join(root, pat)))]


def tags(pat):
    return [t for t in CHIP if glob.glob(os.path.join(D, pat.format(t=t)))]


# ---------- item 1: gpt-oss through the chat endpoint ----------
def bench_rows(ds, c=None):
    r = {"per_user": [1000 / d["median_tpot_ms"] for d in ds if d.get("median_tpot_ms")],
         "out_tps": [d.get("output_throughput") for d in ds], "ttft": [d.get("median_ttft_ms") for d in ds],
         "accept": [d.get("spec_decode_acceptance_length") for d in ds], "n": len(ds)}
    if c:
        # output tok/s / C: per-user speed from the server's token count and the run's wall time, valid while C slots are busy
        r["tput_c"] = [d["output_throughput"] / c for d in ds if d.get("output_throughput")]
        # share of each request's wall time (duration x C / requests) that the client saw tokens arriving: well under 1
        # means the stream went quiet while the server kept generating, which leaves TPOT meaningless
        r["stream_cover"] = [d["median_e2el_ms"] / (d["duration"] * 1000 * c / d["completed"]) for d in ds
                             if d.get("median_e2el_ms") and d.get("duration") and d.get("completed")]
    return r


def item1(out, md):
    pts = defaultdict(list)
    for p in glob.glob(os.path.join(G, "*_chat_*_c*_s*.json")):
        m = re.match(r"([a-z0-9]+)_chat_(base|eagle3|ngram)_(sharegpt|in3072_out1024)_(t0|tdef)_c(\d+)_s(\d+)\.json$",
                     os.path.basename(p))
        if m:
            pts[(m.group(1), m.group(3), m.group(4), int(m.group(5)), m.group(2))].append(json.load(open(p)))
    if not pts:
        return
    md += ["## 1. gpt-oss-20b through the chat endpoint (`gptoss_vllm_bench_v2.sh <tag> chat`)", "",
           "Every request went to `/v1/chat/completions` (`--backend openai-chat`), so gpt-oss saw its chat template; "
           "round 2's spec runs sent raw prompts to `/v1/completions`. Prefix caching off; session K at concurrency C uses "
           "`--seed 10C+K`; 3 sessions per point (12 prompts at C=1, else max(4C, 32)). t0 = `--temperature 0`; default = "
           "the server's default sampling. EAGLE-3: `RedHatAI/gpt-oss-20b-speculator.eagle3`, 3 speculative tokens; "
           "n-gram: 3 tokens, prompt lookup up to 4. Acceptance length counts the target token (1.0 = no draft accepted). "
           "Per-user speed: ShareGPT = 1000 / median TPOT (requests end at EOS or 1024 tokens, no `--ignore-eos`); "
           "random 3:1 = output tok/s ÷ C. Under the chat template gpt-oss finishes its reply to a random-token prompt "
           "after a few hundred tokens; `--ignore-eos` makes the server generate on to the requested length, but those "
           "tokens come after the end of the reply and are never streamed, so the client's last chunk arrives early "
           "(the stream covers the share of each request's wall time given in the line under each random table) and its "
           "TPOT divides the time to the last visible chunk by all ~1,050 tokens. Output tok/s uses the server's token "
           "count and the run's wall time, so it holds; acceptance on the forced tokens past the end of a reply says "
           "little about a draft model on real text. Mean [min–max] over sessions; speed-up = spec per-user / base "
           "per-user at the same point.", ""]
    rec = []
    for tag in [t for t in CHIP if any(k[0] == t for k in pts)]:
        for data in ("sharegpt", "in3072_out1024"):
            for temp in ("t0", "tdef"):
                cs = sorted({k[3] for k in pts if k[:3] == (tag, data, temp)})
                if not cs:
                    continue
                md += [f"### {CHIP[tag]}, {'ShareGPT' if data == 'sharegpt' else 'random 3:1 (±50%)'}, "
                       f"{'temperature 0' if temp == 't0' else 'default sampling'}", "",
                       "| C | base per-user tok/s | base TTFT ms | EAGLE-3 per-user | EAGLE-3 accept | EAGLE-3 speed-up | "
                       "n-gram per-user | n-gram accept | n-gram speed-up |", "|---|---|---|---|---|---|---|---|---|"]
                K = "per_user" if data == "sharegpt" else "tput_c"
                cov = []
                for c in cs:
                    r = {s: bench_rows(pts.get((tag, data, temp, c, s), []), c) for s in ("base", "eagle3", "ngram")}
                    for s in r:
                        r[s]["shown"] = r[s][K]
                    cov += [f"{s} C={c}: {rng(r[s]['stream_cover'], 2)}" for s in r if r[s]["stream_cover"]]
                    b = mean(r["base"]["shown"])
                    sp = {s: (mean(r[s]["shown"]) / b if b and r[s]["shown"] else None) for s in ("eagle3", "ngram")}
                    rec.append({"tag": tag, "data": data, "temp": temp, "c": c} | {s: r[s] for s in r} |
                               {f"{s}_speedup": sp[s] for s in sp})
                    md.append(f"| {c} | {rng(r['base']['shown'])} | {rng(r['base']['ttft'])} | "
                              f"{rng(r['eagle3']['shown'])} | {rng(r['eagle3']['accept'], 2)} | "
                              f"{f(sp['eagle3'], 2) + '×' if sp['eagle3'] else '–'} | "
                              f"{rng(r['ngram']['shown'])} | {rng(r['ngram']['accept'], 2)} | "
                              f"{f(sp['ngram'], 2) + '×' if sp['ngram'] else '–'} |")
                md.append("")
                if data != "sharegpt" and cov:
                    md += ["Stream coverage (last visible chunk ÷ request wall time): " + "; ".join(cov) + ".", ""]
    out["gptoss_chat"] = rec


# ---------- item 2: H100 high concurrency, 3 sessions ----------
def item2(out, md):
    pts = defaultdict(list)
    for p in glob.glob(os.path.join(G, "*_base_hic_in3072_out1024_c*_s*.json")):
        m = re.match(r"([a-z0-9]+)_base_hic_in3072_out1024_c(\d+)_s(\d+)\.json$", os.path.basename(p))
        if m:
            pts[(m.group(1), int(m.group(2)))].append(json.load(open(p)))
    if not pts:
        return
    md += ["## 2. gpt-oss-20b, random 3:1 at high concurrency, 3 sessions (`gptoss_vllm_bench_v2.sh <tag> hic`)", "",
           "Round 2's v2 client settings (completions endpoint, ±50% lengths, `--ignore-eos`, caching off, warm-up seed "
           "99999 with C prompts, session seeds 10C+K, max(4C, 32) prompts). Round 2 columns: the 3-session main sweep on "
           "`h100v2` and the single fresh-server rechecks (`gptoss_v2/recheck/`).", "",
           "Two passes on the same Lambda H100: `h100r3` is the node's first vLLM server, started with empty compile caches, "
           "so Triton compiled vLLM's MoE routing kernels for each new batch shape while it served (at least 540 cubins "
           "between 17:56 and 18:06 UTC, see runs/README.md); `h100r3b` is a new server with the same settings started "
           "after the node's other items, when those kernels were already in the cache.", "",
           "| pass | C | sessions | per-user tok/s | output tok/s | median TTFT ms | round 2 main sweep | round 2 recheck |",
           "|---|---|---|---|---|---|---|---|"]
    rec = []
    for (tag, c), ds in sorted(pts.items()):
        r = bench_rows(ds)
        t2 = R2TAG.get(tag, "")
        main = [1000 / d["median_tpot_ms"] for _, d in jl(f"{t2}_base_in3072_out1024_c{c}_s*.json", G2)]
        rc = [1000 / d["median_tpot_ms"] for _, d in jl(f"{t2}_recheck_in3072_out1024_c{c}_s*.json", os.path.join(G2, "recheck"))]
        rec.append({"tag": tag, "c": c, **r, "r2_main": main, "r2_recheck": rc})
        md.append(f"| {tag} | {c} | {r['n']} | {rng(r['per_user'], 1)} | {rng(r['out_tps'])} | {rng(r['ttft'])} | "
                  f"{rng(main, 1)} | {rng(rc, 1)} |")
    md.append("")
    out["gptoss_hic"] = rec


# ---------- item 3: decode attention kernel, tuned GEMV ----------
def item3(out, md):
    tg = tags("{t}_E4_*_1.json")
    if tg:
        md += ["## 3a. E4 Llama-1B step: torch SDPA vs FlashInfer's decode kernel", "",
               "`decode_floor_bench.py --only llama --attn <sdpa|flashinfer> --e4 'b=1;kv=1024,4096;fused=1'`, one fresh "
               "process per value, CUPTI detached. SDPA lets torch pick (cuDNN on B200 picks a prefill-style kernel for a "
               "1-token query); FlashInfer = `single_decode_with_kv_cache`. Graph µs, mean [min–max] over processes; round 2 "
               "= the clean SDPA reruns (`followup2/<tag>_E4_fixed_*.json`).", "",
               "| chip | KV | SDPA fused | FlashInfer fused | Δ µs | SDPA compiled | FlashInfer compiled | Δ µs | round 2 SDPA fused / compiled | kernels SDPA / FI |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        rec = []
        for tag in tg:
            cell = defaultdict(lambda: defaultdict(list))
            for attn in ("sdpa", "flashinfer"):
                for _, d in jl(f"{tag}_E4_{attn}_[0-9].json"):   # not *_nohdr (B200 first pass, no Python.h)
                    for r in d.get("llama", []) if isinstance(d.get("llama"), list) else []:
                        if r["batch"] == 1 and r["fused"]:
                            cell[(attn, r["kv_len"])]["g"].append(r["graph_us"]["median"])
                            if isinstance(r.get("compiled_graph_us"), dict):
                                cell[(attn, r["kv_len"])]["c"].append(r["compiled_graph_us"]["median"])
                            cell[(attn, r["kv_len"])]["k"].append(r.get("kernels"))
            for kv in (1024, 4096):
                r2 = defaultdict(list)
                for _, d in jl(f"{R2TAG.get(tag, '')}_E4_fixed_*.json", F2):
                    for r in d.get("llama", []):
                        if r["batch"] == 1 and r["fused"] and r["kv_len"] == kv:
                            r2["g"].append(r["graph_us"]["median"])
                            if isinstance(r.get("compiled_graph_us"), dict):
                                r2["c"].append(r["compiled_graph_us"]["median"])
                s, fi = cell[("sdpa", kv)], cell[("flashinfer", kv)]
                dg = mean(fi["g"]) - mean(s["g"]) if s["g"] and fi["g"] else None
                dc = mean(fi["c"]) - mean(s["c"]) if s["c"] and fi["c"] else None
                rec.append({"tag": tag, "kv": kv, "sdpa": dict(s), "flashinfer": dict(fi), "r2": dict(r2)})
                md.append(f"| {CHIP[tag]} | {kv // 1024}k | {rng(s['g'])} | {rng(fi['g'])} | {f(dg, 0)} | {rng(s['c'])} | "
                          f"{rng(fi['c'])} | {f(dc, 0)} | {f(mean(r2['g']), 0)} / {f(mean(r2['c']), 0)} | "
                          f"{f(mean(s['k']), 0)} / {f(mean(fi['k']), 0)} |")
        md.append("")
        out["e4_attn"] = rec
    ks = []
    for p in sorted(glob.glob(os.path.join(D, "*_kernsum.log"))):
        ks += [l.strip() for l in open(p) if "replays" in l]
    if ks:
        md += ["### nsys traces of the fused b1 KV-1k step (`nsys_e4.py ... --attn`), in-graph kernel time per replay", ""] + \
              [f"- {l}" for l in ks] + ["", "Top-20 kernels per trace: `kernsum/<trace>_replay_kern_sum.csv`. The attention "
              "kernels' own time per layer is in those files (16 layers per step).", ""]
        att = []
        for p in sorted(glob.glob(os.path.join(D, "kernsum", "*_replay_kern_sum.csv"))):
            for r in csv.DictReader(open(p)):
                nm = r.get("Name") or r.get("name") or ""
                if re.search(r"attn|attention|fmha|flash|decode|sdpa|cudnn", nm, re.I):
                    us = float(r["Per replay (us)"]) if r.get("Per replay (us)") else None
                    att.append((os.path.basename(p).replace("_replay_kern_sum.csv", ""), nm[:90], us))
        if att:
            md += ["| trace | attention kernel | µs per replay | µs per layer |", "|---|---|---|---|"] + \
                  [f"| {t} | `{n}` | {f(u)} | {f(u / 16 if u else None, 2)} |" for t, n, u in att] + [""]
    tg = tags("{t}_gemvsplitk_1.json")
    if tg:
        by = {t: jl(f"{t}_gemvsplitk_[0-9].json") for t in tg}
        names = list(next(iter(by.values()))[0][1]["shapes"])
        md += ["## 3b. Cold GEMV at Llama-1B's projection sizes: cuBLAS vs a Triton GEMV with more loads in flight", "",
               "`gemv_splitk.py`: each point a CUDA graph rotating through weight copies totalling ≥ 3× L2 (as "
               "`gemv_shapes.py`). Triton = best of a sweep over split-K (1–8, atomic fp32 accumulate with no extra kernel), "
               "rows per program (4–32), K tile (256/512), warps (4/8) and pipeline stages (2–4); best config in "
               "`summary.json`. µs per GEMV, mean of processes. Speed-up = H100 µs / B200 µs; the pure-read HBM ratio is "
               f"{HBM:.2f}×.", "",
               "| shape | MB | " + " | ".join(f"{CHIP[t]} cuBLAS (linear) | {CHIP[t]} Triton best | {CHIP[t]} TB/s best"
                                            for t in tg) + (" | speed-up cuBLAS | speed-up Triton | speed-up best of both |"
                                                            if len(tg) == 2 else ""),
               "|---|---|" + "---|" * (3 * len(tg)) + ("---|---|---|" if len(tg) == 2 else "")]
        rec = {}
        for n in names:
            row, vals = [], {}
            for t in tg:
                sh = [d["shapes"][n] for _, d in by[t]]
                cu = mean([min(s["cublas_mm_us"], s["cublas_linear_us"]) for s in sh])
                cl = mean([s["cublas_linear_us"] for s in sh])
                tb = mean([s["best"]["us"] for s in sh if s.get("best")])
                vals[t] = (cu, cl, tb, sh[0]["MB"], [s.get("best") for s in sh])
                row += [f"{f(cl, 2)}", f"{f(tb, 2)}", f"{f(sh[0]['MB'] * 2**20 / (min(cu, tb or 1e9) * 1e-6) / 1e12, 2)}"]
            line = f"| {n} | {vals[tg[0]][3]:.0f} | " + " | ".join(row)
            if len(tg) == 2 and "b200r3" in vals and "h100r3" in vals:
                b, h = vals["b200r3"], vals["h100r3"]
                s_cu = h[1] / b[1] if b[1] else None
                s_tr = h[2] / b[2] if b[2] and h[2] else None
                s_best = min(h[0], h[2] or 1e9) / min(b[0], b[2] or 1e9)
                line += f" | {f(s_cu, 2)}× | {f(s_tr, 2)}× | {f(s_best, 2)}× ({s_best / HBM:.0%} of HBM ratio)"
            md.append(line + " |")
            rec[n] = {t: {"cublas_best_us": vals[t][0], "cublas_linear_us": vals[t][1], "triton_best_us": vals[t][2],
                          "triton_best_configs": vals[t][4]} for t in vals}
        md.append("")
        out["gemv_splitk"] = rec


# ---------- item 4: MI350X ----------
def amd_rows(tag):
    rows = []
    for p in glob.glob(os.path.join(D, f"clocks_{tag}*.csv")):
        for r in csv.reader(open(p)):
            try:
                rows.append((float(r[0]), float(r[3]), float(r[1])))   # amd_power_log: t, W, J, gfx MHz, mem MHz
            except (ValueError, IndexError):
                pass
    return sorted(rows)


def item4(out, md):
    tg = [t for t in ("mi350x3", "mi355x3") if glob.glob(os.path.join(D, f"{t}_*.json"))]
    if not tg:
        return
    rec = {}
    for tag in tg:
        rows = amd_rows(tag)
        lines = []
        for be in ("flash_attn", "aiter_fa", "torch_sdpa"):
            ds = jl(f"{tag}_sustain_{be}_*.json")
            if not ds:
                continue
            per = []
            for p, d in ds:
                cl = p.replace(".json", "_clocks.jsonl")
                ts = [json.loads(x)["t"] for x in open(cl) if x.strip()] if os.path.exists(cl) else []
                ph = {}
                # sustain_clock: GEMM window then attention window; each about --secs long. Split the run's power rows
                # by the largest gap in time between the two phases' high-power stretches.
                if ts:
                    t0, t1 = ts[0], ts[-1]
                    hi = [r for r in rows if t0 <= r[0] <= t1 and r[2] > 300]
                    if hi:
                        gaps = [(hi[i + 1][0] - hi[i][0], i) for i in range(len(hi) - 1)]
                        g, i = max(gaps) if gaps else (0, len(hi) - 1)
                        a, b = hi[:i + 1], hi[i + 1:]
                        for name, seg in (("gemm", a), ("attn", b)):
                            if len(seg) > 4:
                                seg = seg[2:]   # skip the ramp
                                ph[name] = {"w_median": st.median(r[2] for r in seg), "mhz_median": st.median(r[1] for r in seg),
                                            "rows": len(seg)}
                per.append({"gemm_tflops": d["gemm"]["tflops"], "attn_tflops": d["attn"]["tflops"], "power": ph,
                            "gemm_mhz": d["gemm"]["clk_median_mhz"], "attn_mhz": d["attn"]["clk_median_mhz"]})
            aw = [p["power"].get("attn", {}).get("w_median") for p in per]
            at = [p["attn_tflops"] for p in per]
            pj = [w / t for w, t in zip(aw, at) if w and t]          # W / TFLOPS = pJ per FLOP
            gw = [p["power"].get("gemm", {}).get("w_median") for p in per]
            gt = [p["gemm_tflops"] for p in per]
            gpj = [w / t for w, t in zip(gw, gt) if w and t]
            rec.setdefault(tag, {})[be] = {"runs": per, "attn_pj_per_flop": pj, "gemm_pj_per_flop": gpj}
            lines.append(f"| {be} | {len(per)} | {rng(at)} | {rng([p['attn_mhz'] for p in per])} | {rng(aw)} | "
                         f"{rng(pj, 3)} | {rng(gt)} | {rng(gw)} | {rng(gpj, 3)} | "
                         f"{'; '.join(str(p['power'].get('attn', {}).get('rows', '–')) for p in per)} |")
        if lines:
            md += [f"## 4. {CHIP[tag]}: energy per FLOP for two attention kernels (sustain_clock.py)", "",
                   "30 s BF16 GEMM 8192³ then 30 s attention B16 H16 S8192 D128 non-causal, one process per run, all in one "
                   "session. Kernels, from a profile of each backend in a fresh process (`" + tag + "_kernel_names.txt`): `flash_attn` = "
                   "ROCm's flash-attention package, Composable Kernel's `ck_tile::FmhaFwdKernel`; `aiter_fa` = aiter's assembly "
                   "kernel `aiter::fmha_fwd_hd128_bf16` (round 2's); `torch_sdpa` = PyTorch SDPA, which on this ROCm build "
                   "dispatches non-causal attention to that same aiter kernel, so it repeats `aiter_fa` rather than adding a "
                   "third kernel. The card's power cap is 1000 W; every phase ran at it. "
                   "Power = median socket power from `amd_power_log.py` (amdsmi, 0.5 s) over each phase after its first 1 s; "
                   "pJ per FLOP = W / TFLOPS. TunableOp off.", "",
                   "| attention kernel | runs | attention TFLOPS | attention MHz | attention W | attention pJ/FLOP | GEMM TFLOPS | GEMM W | GEMM pJ/FLOP | attention log rows |",
                   "|---|---|---|---|---|---|---|---|---|---|"] + lines + [""]
        e5 = [d.get("pdl", {}).get("no_pdl", {}).get("per_kernel_us") for _, d in jl(f"{tag}_E5_*.json")]
        if any(e5):
            rec.setdefault(tag, {})["e5_per_kernel_us"] = e5
            md += [f"**{CHIP[tag]} E5 minimal kernel** (`decode_floor_bench.py --only pdl`; no PDL on ROCm, so the same "
                   f"1-block Triton kernel chained 200 times in a HIP graph): {rng(e5, 3)} µs per kernel over {len(e5)} fresh "
                   "processes. Round 2's NVIDIA numbers without PDL: H100 1.00, B200 0.92 µs.", ""]
    out["amd"] = rec


# ---------- item 5: production engine at batch 1 ----------
def item5(out, md):
    E = os.path.join(D, "engine")
    pts = defaultdict(list)
    for p in glob.glob(os.path.join(E, "*_c1_s*.json")):
        m = re.match(r"([a-z0-9]+)_(vllm|sglang)_c1_s\d+\.json$", os.path.basename(p))
        if m:
            pts[(m.group(1), m.group(2))].append(json.load(open(p)))
    if not pts:
        return
    md += ["## 5. A production engine at batch 1: Llama-3.2-1B bf16, one user, 256 in / 512 out (`llama1b_engine.sh`)", "",
           "vLLM 0.35.0 (image `vllm/vllm-openai:v0.35.0`) with CUDA graphs on (default), prefix caching off; SGLang where it "
           "installed. 3 sessions of 10 requests at concurrency 1 after a 4-request warm-up. Step µs = median TPOT, which "
           "includes everything between tokens (sampling, scheduling, detokenization). Effective TB/s = "
           f"{STEP_MIB} MiB per step (weights with the LM head; the KV cache adds under 20 MiB) / step time.", "",
           "| chip | engine | per-user tok/s | step µs (median TPOT) | median TTFT ms | effective TB/s | sessions |",
           "|---|---|---|---|---|---|---|"]
    rec = []
    for (tag, eng), ds in sorted(pts.items(), key=lambda kv: (list(CHIP).index(kv[0][0]), kv[0][1])):
        tp = [d["median_tpot_ms"] * 1000 for d in ds if d.get("median_tpot_ms")]
        tb = [STEP_MIB * 2**20 / (t * 1e-6) / 1e12 for t in tp]
        rec.append({"tag": tag, "engine": eng, "step_us": tp, "ttft_ms": [d.get("median_ttft_ms") for d in ds], "tbps": tb})
        md.append(f"| {CHIP[tag]} | {eng} | {rng([1e6 / t for t in tp])} | {rng(tp)} | "
                  f"{rng([d.get('median_ttft_ms') for d in ds])} | {rng(tb, 2)} | {len(ds)} |")
    md.append("")
    by = {(r["tag"], r["engine"]): mean(r["step_us"]) for r in rec}
    for eng in ("vllm", "sglang"):
        b, h = by.get(("b200r3", eng)), by.get(("h100r3", eng))
        if b and h:
            md.append(f"- {eng}: B200 speed-up over H100 {h / b:.2f}×, {h / b / HBM:.0%} of the {HBM:.2f}× pure-read ratio "
                      "(the share of its pure-read bandwidth the B200 keeps, relative to the H100's share).")
    tr = jl("engine/*_vllm_decode_trace.json")
    if tr:
        md += ["", "vLLM decode steps under nsys (`vllm_decode_trace.py`, engine in-process, one 256-token prompt, 512 tokens, "
               "`--cuda-graph-trace=node`): the most common kernel count per graph launch is the batch-1 decode graph.", "",
               "| chip | kernels per decode graph | graph span µs | kernel µs | idle in graph µs | launch-to-launch µs | per-token wall µs (whole capture) |",
               "|---|---|---|---|---|---|---|"]
        for p, d in tr:
            tag = os.path.basename(p).split("_")[0]
            md.append(f"| {CHIP.get(tag, tag)} | {d['kernels_per_decode_graph']} | {f(d['graph_span_us'])} | "
                      f"{f(d['graph_kernel_us'])} | {f(d['graph_idle_us'])} | {f(d.get('launch_to_launch_us'))} | "
                      f"{f(d.get('per_token_wall_us'))} |")
        md.append("")
        gk = {os.path.basename(p).split("_")[0]: d["graph_kernel_us"] for p, d in tr}
        tr_ll = {os.path.basename(p).split("_")[0]: d.get("launch_to_launch_us") or 0 for p, d in tr}
        if "b200r3" in gk and "h100r3" in gk:
            r = gk["h100r3"] / gk["b200r3"]
            sv = by.get(("h100r3", "vllm")), by.get(("b200r3", "vllm"))
            md += [f"Inside the decode graph the B200 is {r:.2f}× the H100 ({100 * r / HBM:.0f}% of the 2.05× pure-read "
                   f"ratio); the served step is {sv[0] / sv[1]:.2f}× ({100 * sv[0] / sv[1] / HBM:.0f}%). The rest of each "
                   f"served step ({sv[1] - gk['b200r3']:.0f} µs on the B200, {sv[0] - gk['h100r3']:.0f} µs on the H100) is "
                   "outside the graph: the in-process traces show 16–18 more kernels per step and a gap between graph launches. "
                   "The B200 spends more time outside the graph than the H100 does, on a different host CPU. The in-process "
                   "run under nsys is not the served engine (launch-to-launch "
                   f"{tr_ll.get('b200r3', 0):.0f} vs served {sv[1]:.0f} µs on the B200, {tr_ll.get('h100r3', 0):.0f} vs "
                   f"{sv[0]:.0f} on the H100), so take only its in-graph times next to the served numbers.", ""]
    out["engine"] = rec


def main():
    out, md = {}, ["# Round 3 (2026-12-14)", "",
                   "Generated by summarize_round3.py from runs/round3/. See runs/README.md (Round 3) for nodes, stacks and caveats.", ""]
    for fn in (item1, item2, item3, item4, item5):
        try:
            fn(out, md)
        except Exception as ex:   # keep the other sections if one is incomplete
            md += [f"<!-- {fn.__name__} failed: {ex!r} -->", ""]
            print(fn.__name__, "failed:", repr(ex))
    open(os.path.join(D, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
    json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()
