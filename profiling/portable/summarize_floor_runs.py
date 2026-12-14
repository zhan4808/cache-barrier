"""
summarize_floor_runs.py: one table per experiment from runs/*.json and runs/clocks_*.csv
(the output of decode_floor_bench.py), plus in-graph kernel timing from the nsys traces of
nsys_e4.py. Writes runs/SUMMARY.md and runs/summary.json.

    python summarize_floor_runs.py [runs_dir]

Numbers are means over the separate process sessions (sd = population sd across sessions).
Each session's own value is already a median over CUDA-graph replays.

nsys: reads runs/*.sqlite (nsys export --type sqlite <rep>) when present and caches the result in
runs/nsys_e4_summary.json, so the summary can be rebuilt without the large sqlite files.
"""
import glob, json, os, re, sqlite3, statistics as st, sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
TINY_US = 3.0      # a kernel this short moves almost no bytes: its duration is the floor


def read_bw_tbs(gpu_name):
    """Pure-read HBM bandwidth from this folder's measure_params.py output, if there is one."""
    p = os.path.join(HERE, "params_" + gpu_name.lower().replace(" ", "-") + ".json")
    return json.load(open(p)).get("bw_hbm_tbs") if os.path.exists(p) else None

# node tag -> label. h100sxm and h100sxmB are two separate 1x H100 SXM5 instances in different
# Lambda regions; h100sxmB and b200 share one software stack (same image, driver, torch).
NODES = {"h100sxm": "H100 SXM node A", "h100sxmB": "H100 SXM node B", "b200": "B200",
         "b200rp": "B200 (RunPod node, trace only)"}
# trace-only nodes (no full sessions): first-round node whose E4 gives the untraced step (same SKU and stack)
UNTRACED_FROM = {"b200rp": "b200"}
# round-2 E4 reruns with CUPTI detached (runs/followup2/<tag>_E4_fixed_*.json): same SKU and torch, RunPod nodes
CLEAN_E4 = {"b200rp": "b200rp2", "b200": "b200rp2", "h100sxmB": "h100v2", "h100sxm": "h100v2"}


def clean_untraced(tag, batch, kv, fused, compiled):
    v = []
    for p in glob.glob(os.path.join(RUNS, "followup2", f"{CLEAN_E4.get(tag, '-')}_E4_fixed_*.json")):
        for r in json.load(open(p))["llama"]:
            if (r["batch"], r["kv_len"], r["fused"]) == (batch, kv, fused):
                x = r.get("compiled_graph_us") if compiled else r["graph_us"]
                if isinstance(x, dict):
                    v.append(x["median"])
    return st.mean(v) if v else None


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return st.mean(xs), (st.pstdev(xs) if len(xs) > 1 else 0.0)


def f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def pm(xs, nd=2):
    m, s = ms(xs)
    return "–" if m is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def load(pattern):
    return [(p, json.load(open(p))) for p in sorted(glob.glob(os.path.join(RUNS, pattern)))]


def parse_ts(s):
    return datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f")


def load_clocks(tag):
    """{gpu index: [(t, sm MHz, power W)]}. Skips malformed lines: node A's first clock file was
    written by more than one logger at once (see README), so it holds interleaved fragments."""
    out = {}
    for p in sorted(glob.glob(os.path.join(RUNS, f"clocks_{tag}*.csv"))):
        for line in open(p, errors="replace"):
            parts = [x.strip() for x in line.replace("\x00", "").split(",")]
            if len(parts) != 6 or not parts[2].endswith("MHz"):
                continue
            try:
                t = parse_ts(parts[0]); idx = int(parts[1])
                sm = float(parts[2].split()[0]); pw = float(parts[4].split()[0])
            except ValueError:
                continue
            out.setdefault(idx, {})[t] = (sm, pw)          # dict dedupes repeated rows
    return {i: sorted((t, *v) for t, v in d.items()) for i, d in out.items()}


def window(clk, gpu, t0, t1, busy_only=True):
    """SM clock and power samples on one GPU between t0 and t1, optionally only while busy
    (power above idle), so idle gaps between processes do not drag the median down."""
    rows = [r for r in clk.get(gpu, []) if t0 <= r[0] < t1]
    if busy_only and rows:
        idle = min(r[2] for r in clk[gpu])
        busy = [r for r in rows if r[2] > idle + 40]
        rows = busy or rows
    return [r[1] for r in rows], [r[2] for r in rows]


def fit_line(pts):
    """Least squares t = t0 + mb * slope; returns intercept (us) and bandwidth (TB/s)."""
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
    return {"t0_us": my - b * mx, "bw_tbs": 2**20 / b / 1e6 if b > 0 else None, "n": len(pts)}


def nsys_e4():
    """Per-replay in-graph kernel stats from each nsys trace. The first 3 graph replays are the
    warmups in graph_time_us and are dropped. Kernels of one replay share the correlationId of
    the cudaGraphLaunch that issued them."""
    cache = os.path.join(RUNS, "nsys_e4_summary.json")
    out = json.load(open(cache)) if os.path.exists(cache) else {}
    for p in sorted(glob.glob(os.path.join(RUNS, "*.sqlite"))):
        name = os.path.basename(p)[:-7]
        m = re.match(r"(.+?)_e4_b(\d+)_kv(\d+)k_(fused|unfused)(_compiled)?$", name)
        if m:
            tag, batch, kv, proj, comp = m.group(1), int(m.group(2)), int(m.group(3)) * 1024, m.group(4), bool(m.group(5))
        elif name.endswith("_llama_graph"):          # decode_floor_bench.py --nsys: batch 1, KV 1k, unfused
            tag, batch, kv, proj, comp = name[:-12], 1, 1024, "unfused", False
        else:
            continue
        c = sqlite3.connect(p)
        rows = c.execute("select correlationId, start, end from CUPTI_ACTIVITY_KIND_KERNEL "
                         "where graphNodeId is not null order by start").fetchall()
        groups = {}
        for cid, s, e in rows:
            groups.setdefault(cid, []).append((s / 1e3, e / 1e3))
        reps = sorted(groups.values(), key=lambda v: v[0][0])[3:]
        per = []
        for v in reps:
            durs = [e - s for s, e in v]
            gaps = [v[i + 1][0] - v[i][1] for i in range(len(v) - 1)]
            per.append({"kernels": len(v), "sum_kernel_us": sum(durs),
                        "span_us": max(e for _, e in v) - v[0][0],
                        "idle_us": sum(g for g in gaps if g > 0),
                        "overlapping_pairs": sum(1 for g in gaps if g < 0),
                        "tiny_kernels": sum(1 for d in durs if d < TINY_US),
                        "tiny_us": sum(d for d in durs if d < TINY_US),
                        "median_kernel_us": st.median(durs)})
        out[name] = {"tag": tag, "batch": batch, "kv": kv, "proj": proj, "compiled": comp, "replays": len(per),
                     **{k: st.median(r[k] for r in per) for k in per[0]}}
    json.dump(out, open(cache, "w"), indent=1)
    return out


def main():
    md, js = [], {}
    tags = [t for t in NODES if glob.glob(os.path.join(RUNS, f"{t}_*.json"))]

    # ---------- stack ----------
    md += ["# decode_floor_bench results", "",
           "Means over separate process sessions, ± population sd across sessions. "
           "Each session value is itself a median of CUDA-graph replays.", "",
           "## Hardware and stack", "",
           "| node | GPU | SMs | L2 MB | torch | CUDA | driver | power limit | sessions |",
           "|---|---|---|---|---|---|---|---|---|"]
    for tag in tags:
        runs = load(f"{tag}_full_*.json")
        e1 = load(f"{tag}_E1_*.json")
        d = (runs or e1)[0][1]
        stack = open(os.path.join(RUNS, f"{tag}_stack.txt")).read().split()
        plim = d["clocks_start"].splitlines()[0].split(",")[-1].strip()
        md.append(f"| {NODES[tag]} | {d['gpu']} | {d['sms']} | {d['l2_mb']:.1f} | {d['torch']} | {d['cuda']} | "
                  f"{d['driver'].splitlines()[0]} | {plim} | {len(runs)} full, {len(e1)} E1 |")
        js.setdefault(tag, {})["stack"] = {"gpu": d["gpu"], "torch": d["torch"], "cuda": d["cuda"],
                                           "triton": stack[-1], "driver": d["driver"].splitlines()[0]}

    # ---------- E1 ----------
    md += ["", "## E1: launch floor at two locked SM clocks", "",
           "Same probe as measure_params.py (8x[1x64]@[64x16] fp16 bmm, 20 per graph, graph-timed). "
           "Clocks locked with `nvidia-smi -lgc F,F` on GPU 0; 5 separate processes per clock. "
           "\"SM MHz in run\" is the median logged clock while the GPU was busy.", "",
           "| node | locked MHz | SM MHz in run | floor µs (graph) | eager µs |",
           "|---|---|---|---|---|"]
    for tag in tags:
        clk = load_clocks(tag)
        e1 = load(f"{tag}_E1_*.json")
        by = {}
        for p, d in e1:
            F = int(re.search(r"lock(\d+)_", p).group(1))
            by.setdefault(F, []).append(d)
        js[tag]["E1"] = {}
        pts = []
        all_starts = sorted(datetime.strptime(d["time"], "%Y-%m-%dT%H:%M:%S") for _, d in e1)
        for F in sorted(by):
            ds = by[F]
            g = [d["floor"]["t0_graph_us"]["median"] for d in ds]
            e = [d["floor"]["t0_eager_us"]["median"] for d in ds]
            sms = []
            for d in ds:
                t0 = datetime.strptime(d["time"], "%Y-%m-%dT%H:%M:%S")
                later = [t for t in all_starts if t > t0]
                t1 = later[0] if later else t0 + timedelta(seconds=30)
                s, _ = window(clk, 0, t0, t1)
                sms += s
            sm_med = st.median(sms) if sms else None
            md.append(f"| {NODES[tag]} | {F} | {f(sm_med, 0)} | {pm(g, 3)} | {pm(e, 1)} |")
            js[tag]["E1"][F] = {"floor_us": ms(g), "eager_us": ms(e), "sm_mhz_in_run": sm_med}
            pts.append((sm_med or F, st.mean(g)))
        if len(pts) == 2:
            (f1, t1_), (f2, t2_) = sorted(pts)
            b = (t1_ - t2_) / (1e3 / f1 - 1e3 / f2)       # us*GHz = thousands of cycles
            a = t2_ - b * 1e3 / f2
            js[tag]["E1_fit"] = {"fixed_us": a, "cycles": b * 1e3}
    md += ["", "Two-point fit floor = fixed + cycles / f_SM (using the logged clock):", "",
           "| node | fixed µs | SM cycles | clock-scaled share at top clock |", "|---|---|---|---|"]
    for tag in tags:
        if "E1_fit" in js[tag]:
            a, c = js[tag]["E1_fit"]["fixed_us"], js[tag]["E1_fit"]["cycles"]
            top = max(v["sm_mhz_in_run"] or k for k, v in js[tag]["E1"].items())
            md.append(f"| {NODES[tag]} | {a:.2f} | {c:.0f} | {100 * (c / top) / (a + c / top):.0f}% |")

    # ---------- E3 ----------
    md += ["", "## E3: chain of N tiny kernels in one graph (unlocked clocks)", "",
           "Per-kernel µs = graph time / N. The slope between N=800 and N=1600 removes the one-time graph launch.", "",
           "| node | N=50 | N=200 | N=800 | N=1450 | N=1600 | slope 800→1600 µs/kernel | 1,450 × slope (ms) |",
           "|---|---|---|---|---|---|---|---|"]
    for tag in tags:
        runs = load(f"{tag}_full_*.json")
        per = {}
        slopes = []
        for _, d in runs:
            ch = {r["n"]: r for r in d["chain"]}
            for n, r in ch.items():
                per.setdefault(n, []).append(r["per_kernel_us"])
            slopes.append((ch[1600]["chain_us"] - ch[800]["chain_us"]) / 800)
        sm = st.mean(slopes)
        md.append(f"| {NODES[tag]} | " + " | ".join(pm(per[n], 3) for n in (50, 200, 800, 1450, 1600))
                  + f" | {pm(slopes, 3)} | {1450 * sm / 1000:.2f} |")
        js[tag]["E3"] = {"per_kernel_us": {n: ms(v) for n, v in per.items()}, "slope_us": ms(slopes)}

    # ---------- E5 ----------
    md += ["", "## E5: PDL (Triton, 200-kernel chain in one graph)", "",
           "**Inflated (+15–30%).** In these full sessions E5 ran after E4, whose torch-profiler passes left CUPTI attached, "
           "and that slows every later CUDA-graph replay in the process. Clean E5 (separate `--only pdl` processes, same torch "
           "2.15.0+cu132): H100 0.99–1.00 → 0.63–0.64 µs, B200 0.91–0.92 → 0.70–0.72 µs per kernel; see followup2/SUMMARY.md.", "",
           "| node | no PDL µs/kernel | PDL µs/kernel | hidden |", "|---|---|---|---|"]
    for tag in tags:
        runs = load(f"{tag}_full_*.json")
        a = [d["pdl"]["no_pdl"]["per_kernel_us"] for _, d in runs if "no_pdl" in d.get("pdl", {})]
        b = [d["pdl"]["pdl"]["per_kernel_us"] for _, d in runs if "pdl" in d.get("pdl", {})]
        if a and b:
            md.append(f"| {NODES[tag]} | {pm(a, 3)} | {pm(b, 3)} | {100 * (1 - st.mean(b) / st.mean(a)):.0f}% |")
            js[tag]["E5"] = {"no_pdl_us": ms(a), "pdl_us": ms(b)}

    # ---------- E2 ----------
    md += ["", "## E2: batch-1 bf16 GEMV sweep (1–256 MB, K=4096)", "",
           "Fit t = t0 + bytes/BW. \"script\" = the script's own fit (below 0.5×L2, above 1.5×L2, cold). "
           "On B200 the script's above-L2 window (>190 MB) holds only 2 sizes, so it returns nothing; "
           "\"refit\" uses sizes > 1.0×L2 instead (128, 192, 256 MB on B200; 64–256 MB on H100).", "",
           "| node | below L2, cold: t0 µs / TB/s | above L2, cold (script) | above L2, cold (refit) | below L2, warm: t0 µs / TB/s |",
           "|---|---|---|---|---|"]
    for tag in tags:
        runs = load(f"{tag}_full_*.json")
        l2 = runs[0][1]["sweep"]["l2_mb"]
        bl = [d["sweep"]["fit_below_l2_cold"] for _, d in runs]
        ab = [d["sweep"]["fit_above_l2_cold"] for _, d in runs]
        re_ = [fit_line([(r["mb"], r["cold_us"]["median"]) for r in d["sweep"]["rows"] if r["mb"] > l2]) for _, d in runs]
        wm = [fit_line([(r["mb"], r["warm_us"]["median"]) for r in d["sweep"]["rows"] if r["mb"] < 0.5 * l2]) for _, d in runs]

        def cell(fs):
            fs = [x for x in fs if x]
            if not fs:
                return "– (too few sizes)"
            return f"{pm([x['t0_us'] for x in fs], 1)} / {pm([x['bw_tbs'] for x in fs], 2)}"
        md.append(f"| {NODES[tag]} | {cell(bl)} | {cell(ab)} | {cell(re_)} | {cell(wm)} |")
        js[tag]["E2"] = {"below_cold": bl, "above_cold_script": ab, "above_cold_refit": re_, "below_warm": wm}
    md += ["", "Per-size cold medians (µs), mean over sessions:", "",
           "| MB | " + " | ".join(NODES[t] for t in tags) + " |", "|---|" + "---|" * len(tags)]
    sizes = [r["mb"] for r in load(f"{tags[0]}_full_*.json")[0][1]["sweep"]["rows"]]
    for i, mb in enumerate(sizes):
        row = []
        for tag in tags:
            row.append(f(st.mean(d["sweep"]["rows"][i]["cold_us"]["median"] for _, d in load(f"{tag}_full_*.json")), 1))
        md.append(f"| {mb:.0f} | " + " | ".join(row) + " |")

    # ---------- E4 ----------
    md += ["", "## E4: Llama-3.2-1B-shaped decode step (16 layers, random bf16 weights)", "",
           "Step µs, graph-timed (\"graph\") and per call without a graph (\"eager\"). kernels = torch profiler count "
           "on one eager step. Ideal = (weight + KV bytes) / bandwidth; gap = 1 − ideal / step. Two bandwidths: "
           "GEMV BW = what a batch-1 cuBLAS GEMV reaches above L2 on this node (E2 refit), read BW = pure-read "
           "HBM bandwidth from this folder's params_*.json (measure_params.py, earlier nodes). "
           "compiled = torch.compile(mode=\"max-autotune-no-cudagraphs\") captured in a CUDA graph, fused projections only. "
           "The bench's own busy_us (eager profiler) is kept in summary.json but not used: it exceeds the graph step "
           "time in several rows (up to 22% on B200), so it cannot measure in-graph idle time; see the nsys section.", "",
           "**Only the first row of each table (batch 1, KV 1k, unfused) is clean.** Every config's `count_kernels()` runs "
           "torch.profiler, which by default leaves CUPTI attached, and every CUDA-graph replay after that in the same "
           "process is slower by an amount that varies per process. In these sessions it was small: against the second "
           "follow-up's reruns with CUPTI detached (RunPod nodes, same SKU and torch), the later rows sit 2–6% higher on "
           "H100 node B and 3–12% on the B200, where the clean first row differs by −2% and +4%; compiled rows are within "
           "±4%. In fresh `--only llama` processes on the RunPod nodes the same effect reached +20% to +73%. "
           "followup2/SUMMARY.md has the clean reruns of all 12 configs, and `decode_floor_bench.py` now sets "
           "`TEARDOWN_CUPTI=1` by default.", ""]
    for tag in tags:
        runs = load(f"{tag}_full_*.json")
        bw = ms([x["bw_tbs"] for x in js[tag]["E2"]["above_cold_refit"] if x])[0]
        rbw = read_bw_tbs(runs[0][1]["gpu"])
        md += [f"### {NODES[tag]} (GEMV BW {f(bw)} TB/s, read BW {f(rbw)} TB/s)", "",
               "| batch | KV | proj | kernels | graph µs | eager µs | achieved TB/s | gap vs GEMV BW | gap vs read BW | compiled µs | compiled kernels | compiled gap vs GEMV BW | compiled gap vs read BW |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        js[tag]["E4"] = []
        for i in range(len(runs[0][1]["llama"])):
            recs = [d["llama"][i] for _, d in runs]
            r0 = recs[0]
            g = [r["graph_us"]["median"] for r in recs]
            gm = st.mean(g)
            byts = (r0["weight_mb"] + r0["kv_mb"]) * 2**20
            ideal = byts / (bw * 1e12) * 1e6 if bw else None
            rideal = byts / (rbw * 1e12) * 1e6 if rbw else None
            comp = [r["compiled_graph_us"]["median"] for r in recs if "compiled_graph_us" in r]
            ck = [r["compiled_kernels"]["kernels"] for r in recs if "compiled_kernels" in r]
            cm = st.mean(comp) if comp else None
            gap = lambda ide, t: (1 - ide / t) if (ide and t) else None
            row = {"batch": r0["batch"], "kv": r0["kv_len"], "fused": r0["fused"], "kernels": r0["kernels"],
                   "weight_mb": r0["weight_mb"], "kv_mb": r0["kv_mb"],
                   "graph_us": ms(g), "eager_us": ms([r["eager_us"]["median"] for r in recs]),
                   "graph_cold_us": ms([r["graph_cold_us"]["median"] for r in recs]),
                   "eager_profiler_busy_us": ms([r["busy_us"] for r in recs]),
                   "tbs": ms([r["achieved_tbs"] for r in recs]),
                   "ideal_gemv_bw_us": ideal, "ideal_read_bw_us": rideal,
                   "gap_gemv_bw": gap(ideal, gm), "gap_read_bw": gap(rideal, gm),
                   "compiled_us": ms(comp) if comp else None, "compiled_kernels": ck[0] if ck else None,
                   "compiled_gap_gemv_bw": gap(ideal, cm), "compiled_gap_read_bw": gap(rideal, cm),
                   "errors": [r["compiled_error"] for r in recs if "compiled_error" in r]}
            js[tag]["E4"].append(row)
            pc = lambda x: "–" if x is None else f"{100 * x:.0f}%"
            md.append(f"| {row['batch']} | {row['kv'] // 1024}k | {'fused' if row['fused'] else 'unfused'} | {row['kernels']} | "
                      f"{pm(g, 0)} | {f(row['eager_us'][0], 0)} | {f(row['tbs'][0])} | {pc(row['gap_gemv_bw'])} | {pc(row['gap_read_bw'])} | "
                      f"{pm(comp, 0) if comp else '–'} | {ck[0] if ck else '–'} | {pc(row['compiled_gap_gemv_bw'])} | {pc(row['compiled_gap_read_bw'])} |")
        md.append("")

    # ---------- nsys: in-graph kernel time ----------
    ns = nsys_e4()
    if ns:
        md += ["## E4 in-graph kernel timing (nsys, --cuda-graph-trace=node)", "",
               f"Medians over the timed graph replays of each trace. span = first kernel start to last kernel end. "
               f"idle = sum of positive gaps between consecutive kernels. tiny = kernels under {TINY_US:.0f} µs. "
               "Per-node tracing perturbs timing: the span lands between 2% below and 6% above the untraced step "
               "(which also includes the graph launch), so treat idle as approximate. "
               "Untraced step = this node's E4 mean (compiled column for the compiled trace); for the trace-only "
               "B200 RunPod node it is the first-round B200 node's E4 mean (same SKU, same torch 2.15.0+cu132). Those "
               "untraced steps were timed with CUPTI left attached (all but b1 KV-1k unfused: see the E4 note), so the "
               "next column gives the round-2 rerun with it detached, same SKU and torch, on a RunPod node. "
               "The b200rp traces' kernels ran longer than a round-2 trace of the same fused b1 step on another RunPod B200 "
               "(kernel sum 1448 vs 1311 µs per replay, same 672 kernels and about 110 µs of idle in both; the small "
               "elementwise kernels took 0.2–0.4 µs longer each). That node's clock log has one row, so the cause is unknown.", "",
               "| node | batch | KV | proj | compiled | kernels | untraced step µs | untraced, CUPTI detached (round 2) | traced span µs | Σ kernel µs | idle µs (% span) | tiny kernels | tiny µs (% span) | median kernel µs |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in sorted(ns.items(), key=lambda kv: (kv[1]["tag"], kv[1]["batch"], kv[1]["kv"], kv[1]["proj"], kv[1]["compiled"])):
            unt = None
            for e in js.get(r["tag"], {}).get("E4", []):
                if e["batch"] == r["batch"] and e["kv"] == r["kv"] and e["fused"] == (r["proj"] == "fused"):
                    unt = (e["compiled_us"] or (None,))[0] if r["compiled"] else e["graph_us"][0]
            if unt is None and r["tag"] in UNTRACED_FROM:
                for e in js.get(UNTRACED_FROM[r["tag"]], {}).get("E4", []):
                    if e["batch"] == r["batch"] and e["kv"] == r["kv"] and e["fused"] == (r["proj"] == "fused"):
                        unt = (e["compiled_us"] or (None,))[0] if r["compiled"] else e["graph_us"][0]
            md.append(f"| {NODES.get(r['tag'], r['tag'])} | {r['batch']} | {r['kv'] // 1024}k | {r['proj']} | {'yes' if r['compiled'] else 'no'} | "
                      f"{r['kernels']:.0f} | {f(unt, 0)} | {f(clean_untraced(r['tag'], r['batch'], r['kv'], r['proj'] == 'fused', r['compiled']), 0)} | {r['span_us']:.0f} | {r['sum_kernel_us']:.0f} | "
                      f"{r['idle_us']:.0f} ({100 * r['idle_us'] / r['span_us']:.1f}%) | {r['tiny_kernels']:.0f} | "
                      f"{r['tiny_us']:.0f} ({100 * r['tiny_us'] / r['span_us']:.0f}%) | {r['median_kernel_us']:.2f} |")
        md += ["", "Σ kernel µs can exceed the span: consecutive graph kernels overlap slightly "
               "(next kernel starts before the previous one's end timestamp), so the sum double-counts those overlaps.", ""]
        js["nsys_e4"] = ns

    # ---------- clocks during full runs ----------
    md += ["## Clocks and power during the full (unlocked) sessions", "",
           "| node | GPU | SM MHz median | SM MHz p5–p95 | power W median | power W max |", "|---|---|---|---|---|---|"]
    for tag in tags:
        clk = load_clocks(tag)
        for p, d in load(f"{tag}_full_*.json"):
            gpu = int(re.search(r"_gpu(\d+)_", p).group(1))
            t0 = datetime.strptime(d["time"], "%Y-%m-%dT%H:%M:%S")
            # session end is not recorded; use the next session's start on the same GPU, else +15 min
            others = sorted(datetime.strptime(x["time"], "%Y-%m-%dT%H:%M:%S") for _, x in load(f"{tag}_full_gpu{gpu}_*.json"))
            later = [t for t in others if t > t0]
            t1 = later[0] if later else t0 + timedelta(minutes=15)
            s, w = window(clk, gpu, t0, t1)
            if s:
                ss = sorted(s)
                md.append(f"| {NODES[tag]} | {gpu} | {st.median(s):.0f} | {ss[len(ss) // 20]:.0f}–{ss[19 * len(ss) // 20]:.0f} | "
                          f"{st.median(w):.0f} | {max(w):.0f} |")

    open(os.path.join(RUNS, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
    json.dump(js, open(os.path.join(RUNS, "summary.json"), "w"), indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()
