"""
summarize_followup2.py: tables for the second follow-up round (2026-12-14), written to runs/followup2/SUMMARY.md
and runs/followup2/summary.json. Reads runs/followup2/ and runs/gptoss_v2/ (or the folder given as argv[1],
which must hold followup2/ and gptoss_v2/).

  <tag>_E5_fresh_<i>.json, <tag>_E4_fresh_<i>.json   decode_floor_bench.py --only pdl / --only llama, one process each,
                                                    before the profiler fix (CUPTI left attached after count_kernels)
  <tag>_E4_fixed_<i>.json, <tag>_full_fixed_1.json  the same with TEARDOWN_CUPTI=1 (now the bench's default)
  <tag>_full_noteardown_1.json                      full session with the old behaviour, same stack
  <tag>_e4probe_<mode>_<i>.json                     e4_variance_probe.py
  <tag>_sustain_<backend>_<i>.json (+ _clocks.jsonl) sustain_clock.py; <tag>_sustain_<i>.json on AMD
  <tag>_gemvshapes_<i>.json                         gemv_shapes.py
  attn_<tag>_<i>.json, <tag>_e2long_<i>.json        attn_peak_bench.py, e2_long.py (AMD)
  <tag>_{floor,chain,llama}_<i>.json                decode_floor_bench.py on AMD
  clocks_<tag>.csv                                  nvidia-smi (timestamp, SM MHz, mem MHz, W) or amd_power_log.py
  gptoss_v2/<tag>_<server>_<data>_c<C>_s<K>.json    vllm bench serve; gptoss_v2/ab/ the round-1 A/B
"""
import csv, glob, json, os, re, statistics as st, sys
from collections import defaultdict
from datetime import datetime, timezone
import summarize_extra_runs as X

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
D = os.path.join(ROOT, "followup2")
G = os.path.join(ROOT, "gptoss_v2")
R1 = os.path.join(HERE, "runs")            # round-1 files, for comparisons
CHIP = {"b200rp2": "B200", "h100v2": "H100 SXM", "mi350x2": "MI350X"}
med, f = X.med, X.f


def load(pat):
    return [(p, json.load(open(p))) for p in sorted(glob.glob(os.path.join(D, pat)))]


def rng(v, p=0):
    v = [x for x in v if x is not None]
    if not v:
        return "–"
    return f"{st.mean(v):.{p}f} [{min(v):.{p}f}–{max(v):.{p}f}]" if len(v) > 1 else f"{v[0]:.{p}f}"


def tags():
    return sorted({re.match(r"(?:attn_|clocks_)?([a-z0-9]+)", os.path.basename(p)).group(1)
                   for p in glob.glob(os.path.join(D, "*.json"))} & set(CHIP), key=list(CHIP).index)


# ---------- E5 and E4 ----------
def e4_cells(files):
    cells = defaultdict(lambda: defaultdict(list))
    for _, d in files:
        for r in d.get("llama", []):
            k = (r["batch"], r["kv_len"], r["fused"])
            cells[k]["graph"].append(r["graph_us"]["median"])
            if isinstance(r.get("compiled_graph_us"), dict):
                cells[k]["compiled"].append(r["compiled_graph_us"]["median"])
    return cells


def e4e5(out, md):
    md += ["## E4 and E5: the profiler was inflating every CUDA-graph timing after the first E4 config", "",
           "`decode_floor_bench.py`'s `count_kernels()` runs `torch.profiler` once per E4 config. By default Kineto "
           "leaves CUPTI attached when the profiler exits, and from then on every CUDA-graph replay in that process is "
           "slower, by a per-process amount: the fused b1 KV-1k step went from 1425 µs to 1800–2470 µs on the B200. "
           "So in every earlier E4 run only the first config (b1, KV 1k, unfused, timed before its own profiler pass) "
           "was clean, and every E5 measured after E4 in a full session was inflated. `TEARDOWN_CUPTI=1` makes "
           "Kineto detach when the profiler stops; the bench now sets it by default (`TEARDOWN_CUPTI=0` restores the old "
           "behaviour). Clocks were at maximum and power under 460 W throughout; see the probe table for how this was found.", ""]
    for tag in tags():
        fresh, fixed = load(f"{tag}_E4_fresh_*.json"), load(f"{tag}_E4_fixed_*.json")
        e5 = load(f"{tag}_E5_fresh_*.json")
        rec = out.setdefault(tag, {})
        if e5:
            a = [d["pdl"]["no_pdl"]["per_kernel_us"] for _, d in e5]; b = [d["pdl"]["pdl"]["per_kernel_us"] for _, d in e5]
            rec["E5"] = {"no_pdl": a, "pdl": b}
            md += [f"**{CHIP[tag]} E5** (`--only pdl`, {len(e5)} fresh processes, no profiler involved): "
                   f"{rng(a, 3)} µs per kernel without PDL, {rng(b, 3)} with PDL, "
                   f"{100 * (1 - st.mean(b) / st.mean(a)):.0f}% of the per-kernel cost hidden.", ""]
        if not (fresh or fixed):
            continue
        cf, cx = e4_cells(fresh), e4_cells(fixed)
        rec["E4"] = []
        md += [f"### {CHIP[tag]} E4 (`--only llama`), graph µs, mean [min–max] over processes", "",
               "| batch | KV | proj | CUPTI left attached (before the fix) | CUPTI detached | compiled, attached | compiled, detached |",
               "|---|---|---|---|---|---|---|"]
        for k in sorted(set(cf) | set(cx)):
            b, kv, fu = k
            md.append(f"| {b} | {kv // 1024}k | {'fused' if fu else 'unfused'} | {rng(cf[k]['graph'])} | {rng(cx[k]['graph'])} | "
                      f"{rng(cf[k]['compiled'])} | {rng(cx[k]['compiled'])} |")
            rec["E4"].append({"batch": b, "kv": kv, "fused": fu, "attached": cf[k]["graph"], "detached": cx[k]["graph"],
                              "compiled_attached": cf[k]["compiled"], "compiled_detached": cx[k]["compiled"]})
        md.append("")
        full = load(f"{tag}_full_fixed_*.json") + load(f"{tag}_full_noteardown_*.json")
        if full:
            md += [f"Full sessions on the same {CHIP[tag]} node and stack (E1 → E2 → E3 → E4 → E5 in one process):", "",
                   "| session | E1 µs per kernel in a graph | E4 b1 1k unfused | E4 b1 1k fused | E4 b1 1k compiled | E4 b32 4k fused | E5 no PDL | E5 PDL |",
                   "|---|---|---|---|---|---|---|---|"]
            for p, d in full:
                L = {(r["batch"], r["kv_len"], r["fused"]): r for r in d["llama"]}
                g = lambda k, c="graph_us": (L[k].get(c) or {}).get("median") if k in L else None
                md.append(f"| {'CUPTI detached' if 'fixed' in p else 'CUPTI left attached'} | "
                          f"{f(d['floor']['t0_graph_us']['median'], 3)} | {f(g((1, 1024, False)), 0)} | {f(g((1, 1024, True)), 0)} | "
                          f"{f(g((1, 1024, True), 'compiled_graph_us'), 0)} | {f(g((32, 4096, True)), 0)} | "
                          f"{f(d['pdl']['no_pdl']['per_kernel_us'], 3)} | {f(d['pdl']['pdl']['per_kernel_us'], 3)} |")
            md.append("")


def probes(out, md):
    rows = []
    for tag in tags():
        by = defaultdict(list)
        for p, d in load(f"{tag}_e4probe_*_[0-9].json"):
            mode = re.match(rf"{tag}_e4probe_(.+)_\d+\.json", os.path.basename(p)).group(1)
            by[mode].append(d["graph_us"]["median"])
        if by:
            rows.append((tag, by))
            out.setdefault(tag, {})["probes"] = by
    if not rows:
        return
    desc = {"alone": "fused model only", "after_unfused": "unfused model built, timed and profiled first (as E4 does)",
            "after_unfused_noflush": "the same without the L2-flush pass", "flush_first": "flush buffer, then as after_unfused",
            "after_unfused_noprof": "as after_unfused, profiler skipped", "profile_first": "torch.profiler on one tiny op, then the fused model",
            "profile_first_teardown": "the same with TEARDOWN_CUPTI=1", "unfused": "unfused model only"}
    md += ["### How it was found: `e4_variance_probe.py` (fused b1 KV-1k graph µs, one fresh process per value)", "",
           "| chip | mode | what runs before the fused model | graph µs per process |", "|---|---|---|---|"]
    for tag, by in rows:
        for mode in desc:
            if mode in by:
                md.append(f"| {CHIP[tag]} | {mode} | {desc[mode]} | {', '.join(f'{x:.0f}' for x in by[mode])} |")
    md += ["", "Allocation history and the L2-flush buffer make no difference; one `torch.profiler` session before "
           "the model is enough, and `TEARDOWN_CUPTI=1` removes the effect. The torch-profiler per-kernel durations of "
           "eager steps were the same in fast and slow processes (B200: 1681–1684 µs per step), and under nsys (which "
           "skips the torch profiler) both the alone and after-unfused modes ran at 1412–1426 µs with the same kernels, so "
           "the GPU work is unchanged: the cost is per graph kernel node while CUPTI stays attached.", ""]


# ---------- sustained clocks with power ----------
def nv_clock_rows(tag):
    rows = []
    for p in glob.glob(os.path.join(D, f"clocks_{tag}*.csv")):
        for r in csv.reader(open(p)):
            try:
                rows.append((float(r[0]), float(r[3]), float(r[1])))           # amd_power_log: t, W, J, gfx, mem
                continue
            except (ValueError, IndexError):
                pass
            try:                                                               # nvidia-smi: UTC time, SM MHz, mem MHz, W
                t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
                rows.append((t, float(r[1].split()[0]), float(r[3].split()[0])))
            except (ValueError, IndexError):
                pass
    return sorted(rows)


def phases(rows, t0, t1, cap):
    """the two longest stretches above half the power cap inside [t0, t1]: GEMM then attention"""
    seg, cur = [], []
    for r in rows:
        if t0 <= r[0] <= t1 and r[2] > cap / 2:
            cur.append(r)
        elif cur:
            seg.append(cur); cur = []
    if cur:
        seg.append(cur)
    seg = sorted(sorted(seg, key=len)[-2:], key=lambda s: s[0][0])
    return seg if len(seg) == 2 else None


def sustain(out, md):
    cap = {"b200rp2": 1000, "h100v2": 700, "mi350x2": 1000}
    lines = []
    for tag in tags():
        files = load(f"{tag}_sustain_*.json")
        if not files:
            continue
        rows = nv_clock_rows(tag)
        by = defaultdict(list)
        for p, d in files:
            be = d["attn"]["backend"]
            ph, n = None, (None, None)
            cl = p.replace(".json", "_clocks.jsonl")
            if os.path.exists(cl):
                ts = [json.loads(x)["t"] for x in open(cl) if x.strip()]
                ph = phases(rows, ts[0], ts[-1], cap[tag]) if ts else None
            if ph:
                n = tuple(len(s) for s in ph)
                d["power"] = [{"w_median": med([r[2] for r in s[2:]]), "mhz_median": med([r[1] for r in s[2:]]),
                               "secs": s[-1][0] - s[0][0], "rows": len(s)} for s in ph]
            by[be].append(d)
        for be, ds in by.items():
            pw = [d.get("power") for d in ds if d.get("power")]
            rec = {"gemm_tflops": [d["gemm"]["tflops"] for d in ds], "gemm_mhz": [d["gemm"]["clk_median_mhz"] for d in ds],
                   "attn_tflops": [d["attn"]["tflops"] for d in ds], "attn_mhz": [d["attn"]["clk_median_mhz"] for d in ds],
                   "power": pw}
            out.setdefault(tag, {}).setdefault("sustain", {})[be] = rec
            gw = rng([p[0]["w_median"] for p in pw]) if pw else "–"
            aw = rng([p[1]["w_median"] for p in pw]) if pw else "–"
            nr = "; ".join(f"{p[0]['rows']}/{p[1]['rows']}" for p in pw) if pw else "–"
            lines.append(f"| {CHIP[tag]} | {be} | {rng(rec['gemm_tflops'])} | {rng(rec['gemm_mhz'])} | {gw} | "
                         f"{rng(rec['attn_tflops'])} | {rng(rec['attn_mhz'])} | {aw} | {nr} | {len(ds)} |")
    if lines:
        md += ["## Sustained 30 s GEMM then 30 s attention (sustain_clock.py)", "",
               "BF16 GEMM 8192³, then attention B16 H16 S8192 D128 non-causal. Clock = median over each window after "
               "its first 2 s (sustain_clock.py's own sampler). Power = median of the node's power log over the same phase, "
               "found as the stretch above half the power cap (log rows in each phase given as GEMM/attention).", "",
               "| chip | attention backend | GEMM TFLOPS | GEMM MHz | GEMM W | attention TFLOPS | attention MHz | attention W | log rows | n |",
               "|---|---|---|---|---|---|---|---|---|---|"] + lines + [""]


# ---------- GEMV shapes ----------
def gemv(out, md):
    by = {}
    for tag in tags():
        files = load(f"{tag}_gemvshapes_*.json")
        if files:
            by[tag] = files
    if not by:
        return
    names = list(next(iter(by.values()))[0][1]["shapes"])
    hdr = " | ".join(f"{CHIP[t]} µs (TB/s)" for t in by)
    ratio = "b200rp2" in by and "h100v2" in by
    pr = {t: med([json.load(open(p))["pure_read"]["best_triton_tbs"] for p in glob.glob(os.path.join(R1, f"{t}_e2long_*.json"))])
          for t in ("b200", "h100sxm")}
    hbm = pr["b200"] / pr["h100sxm"] if all(pr.values()) else None
    ratio = ratio and hbm
    md += ["## Llama-1B projection GEMVs, cold (gemv_shapes.py)", ""] + \
          ([f"Speedup = H100 µs / B200 µs; HBM ratio = round-1 pure-read bandwidth, B200 {pr['b200']:.2f} / H100 "
            f"{pr['h100sxm']:.2f} TB/s = {hbm:.2f}×.", ""] if ratio else [])
    md += [
           "Batch-1 `torch.mm(w, x)` per projection shape, rotating through enough weight copies to exceed 3× the "
           "cache (L2, plus the 256 MB Infinity Cache on AMD), whole rounds of the rotation per window, ≥64 GEMVs. "
           "Mean over processes; F.linear times are in summary.json.", "",
           f"| shape (N×K) | MB | {hdr} |" + (" B200 speedup | share of the HBM ratio |" if ratio else ""),
           "|---|---|" + "---|" * len(by) + ("---|---|" if ratio else "")]
    for n in names:
        cells, us = [], {}
        for t, files in by.items():
            s = [d["shapes"][n] for _, d in files]
            us[t] = st.mean(x["us"] for x in s)
            cells.append(f"{us[t]:.2f} ({st.mean(x['TBps'] for x in s):.2f})")
            out.setdefault(t, {}).setdefault("gemv", {})[n] = {"us": [x["us"] for x in s], "TBps": [x["TBps"] for x in s],
                                                              "linear_us": [x.get("linear_us") for x in s]}
        s0 = by[next(iter(by))][0][1]["shapes"][n]
        extra = ""
        if ratio:
            sp = us["h100v2"] / us["b200rp2"]
            extra = f" {sp:.2f}× | {100 * sp / hbm:.0f}% |"
        md.append(f"| {n} ({s0['n']}×{s0['k']}) | {s0['MB']:.0f} | " + " | ".join(cells) + " |" + extra)
    md.append("")


# ---------- gpt-oss ----------
def gptoss(out, md):
    pts = defaultdict(lambda: defaultdict(list))
    for p in glob.glob(os.path.join(G, "*_c*_s*.json")) + glob.glob(os.path.join(G, "recheck", "*_recheck_*_c*_s*.json")):
        m = re.match(r"([a-z0-9]+)_(recheck_)?(?:(base|spec_[a-z0-9]+)_)?((?:in\d+_out\d+)|sharegpt)_c(\d+)_s(\d+)\.json$",
                     os.path.basename(p))
        if not m:
            continue
        d = json.load(open(p))
        if not d.get("median_tpot_ms"):
            continue
        srv = (m.group(3) or "base") + (", fresh-server rerun" if m.group(2) else "")
        pts[(m.group(1), srv, m.group(4))][int(m.group(5))].append(d)
    if not pts:
        return
    md += ["## gpt-oss-20b on vLLM 0.35.0, prefix caching off (gptoss_vllm_bench_v2.sh)", "",
           "Each session uses its own `--seed`, and the server runs `--no-enable-prefix-caching`, so no prompt is served "
           "from cache. Random data uses input range ratio 0.5 and `--ignore-eos`. Per-user tok/s = 1000 / median TPOT; mean "
           "[min–max] over sessions. Spec = EAGLE-3 head (method in `<tag>_spec_method.txt`); its acceptance length counts "
           "the target token, so 1.0 means no draft token was accepted.", ""]
    for key in sorted(pts, key=lambda k: (list(CHIP).index(k[0]), k[2], k[1])):
        tag, srv, data = key
        if srv == "base, fresh-server rerun" and data == "in3072_out1024":
            continue                                   # shown next to the main sweep below
        sp = srv.startswith("spec")
        md += [f"### {CHIP[tag]}, {srv}, {data.replace('_', ' ')}", "",
               "| C | sessions | per-user tok/s | output tok/s | median TTFT ms |" + (" acceptance length |" if sp else ""),
               "|---|---|---|---|---|" + ("---|" if sp else "")]
        rec = []
        for c in sorted(pts[key]):
            ds = pts[key][c]
            pu = [1000 / d["median_tpot_ms"] for d in ds]
            ot = [d["output_throughput"] for d in ds]; tt = [d["median_ttft_ms"] for d in ds]
            al = [d.get("spec_decode_acceptance_length") for d in ds]
            rec.append({"c": c, "per_user": pu, "out_tps": ot, "ttft_ms": tt, "accept_len": al})
            md.append(f"| {c} | {len(ds)} | {rng(pu)} | {rng(ot)} | {rng(tt)} |" + (f" {rng(al, 2)} |" if sp else ""))
        out.setdefault(tag, {}).setdefault("gptoss", {})[f"{srv}_{data}"] = rec
        md.append("")
    # H100 recheck: the main sweep's 3:1 points again on a fresh server (recheck/), C=8 from the warm-up check (warm/)
    rc = defaultdict(list)
    for p in glob.glob(os.path.join(G, "recheck", "*_recheck_in3072_out1024_c*_s*.json")) + \
             glob.glob(os.path.join(G, "warm", "*_warm_c8_r*_s*.json")):
        m = re.match(r"([a-z0-9]+)_(?:recheck_in3072_out1024_c(\d+)_s\d+|warm_c(8)_r\d+_s\d+)\.json$", os.path.basename(p))
        d = json.load(open(p))
        if m and d.get("median_tpot_ms"):
            rc[(m.group(1), int(m.group(2) or m.group(3)))].append(d)
    if rc:
        tg = sorted({t for t, _ in rc})
        for tag in tg:
            main = pts.get((tag, "base", "in3072_out1024"), {})
            md += [f"### {CHIP[tag]}, base, in3072 out1024: main sweep vs a later fresh server", "",
                   "The main sweep's random 3:1 points on this node ran slower than the same client settings and seeds on "
                   "fresh servers at the end of the session (C=8: the main sweep's three prompt sets twice, `warm/`; the rest in "
                   "`recheck/`), and its C=8 sessions spread widely with the GPU near idle for stretches at full clock. The "
                   "EAGLE-3 3:1 points were slow the same way, while the 8:1 and ShareGPT points, run on the same servers "
                   "between them, match their reruns within about 6%. Ruled out: prefix caching (off in all), the node "
                   "script's 500 ms nvidia-smi logger (on/off alternated at C=32 on one server: 109.0 and 107.5 tok/s with it, "
                   "109.7 without), and lazy Triton compiles (vLLM compiles MoE routing kernels lazily during serving on the H100, "
                   "which slowed the session they landed in by 17%, but the main sweep's last compile came 9 s into its "
                   "first C=8 session and the slowdown lasted through C=16 and beyond). "
                   "The cause is not known. Use the fresh-server numbers for the H100 3:1 curve and spec rows.", "",
                   "| C | main sweep per-user tok/s | recheck per-user tok/s | main median TTFT ms | recheck median TTFT ms | recheck sessions |",
                   "|---|---|---|---|---|---|"]
            rows = []
            for c in sorted({c for t, c in rc if t == tag}):
                a, b = main.get(c, []), rc[(tag, c)]
                pa = [1000 / d["median_tpot_ms"] for d in a]; pb = [1000 / d["median_tpot_ms"] for d in b]
                rows.append({"c": c, "main": pa, "recheck": pb, "ttft_main": [d["median_ttft_ms"] for d in a],
                             "ttft_recheck": [d["median_ttft_ms"] for d in b], "out_tps_recheck": [d["output_throughput"] for d in b]})
                md.append(f"| {c} | {rng(pa)} | {rng(pb)} | {rng([d['median_ttft_ms'] for d in a])} | "
                          f"{rng([d['median_ttft_ms'] for d in b])} | {len(b)} |")
            out.setdefault(tag, {})["gptoss_recheck"] = rows
            md.append("")
    ab = defaultdict(dict)
    for p in glob.glob(os.path.join(G, "ab", "*_ab_cache*_c*.json")):
        m = re.match(r"([a-z0-9]+)_ab_cache(on|off)_c(\d+)\.json$", os.path.basename(p))
        d = json.load(open(p))
        if m and d.get("median_tpot_ms"):
            ab[m.group(1)][(m.group(2), int(m.group(3)))] = d
    for tag, v in ab.items():
        cs = sorted({c for _, c in v})
        md += [f"### Round-1 settings, prefix caching on vs off ({CHIP[tag]})", "",
               "Round 1's exact client settings (fixed 3072 in / 1024 out, `--seed 0`, prompts = max(3C, 16), C = 1…64 in order "
               "on one server). With seed 0 and fixed lengths, vLLM's random dataset gives prompt i the same tokens whatever "
               "the prompt count, so every point began with prompts the previous point had already sent. Round 1 column: "
               "`runs/gptoss/h100sxm_runpod_*` (same image and settings, cache on).", "",
               "| C | prompts | per-user tok/s, cache on | cache off | round 1 | median TTFT ms, cache on | cache off | round 1 |",
               "|---|---|---|---|---|---|---|---|"]
        rows = []
        for c in cs:
            on, off = v.get(("on", c)), v.get(("off", c))
            r1p = os.path.join(R1, "gptoss", f"h100sxm_runpod_in3072_out1024_c{c}.json")
            r1 = json.load(open(r1p)) if os.path.exists(r1p) else None
            pu = lambda d: 1000 / d["median_tpot_ms"] if d else None
            tt = lambda d: d["median_ttft_ms"] if d else None
            rows.append({"c": c, "on": pu(on), "off": pu(off), "r1": pu(r1), "ttft_on": tt(on), "ttft_off": tt(off), "ttft_r1": tt(r1)})
            md.append(f"| {c} | {max(3 * c, 16)} | {f(pu(on))} | {f(pu(off))} | {f(pu(r1))} | {f(tt(on), 0)} | {f(tt(off), 0)} | {f(tt(r1), 0)} |")
        out.setdefault(tag, {})["gptoss_ab"] = rows
        md += ["", "Caching moves TTFT a lot and per-user decode speed little (within 6% either way up to C=32, 9–16% faster with "
               "caching at C=48–64). Round 1's per-user speeds reproduce within about 8%; its TTFT reflects cached prompts. "
               "Against the varied-length v2 workload (`--random-range-ratio 0.5`, fresh-server reruns above), these fixed-length "
               "runs with caching off are 9–12% faster per user at C=8–64: with fixed lengths each wave of requests prefills "
               "together and then decodes without new prefills arriving.", ""]


# ---------- AMD extras ----------
def amd(out, md):
    tag = "mi350x2"
    if not glob.glob(os.path.join(D, f"*{tag}*.json")):
        return
    X.D = D
    a, amd_md = X.attn()
    e, e_md = X.e2long()
    md += ["## MI350X (amd_followup_node.sh)", ""]
    if amd_md:
        md += ["### Attention vs spec and own GEMM (TunableOp on, after a warm-up session that filled the tuning table)", ""] + amd_md
    if e_md:
        md += ["### Pure-read bandwidth and long-window E2 (rotation ≥ 3 × (L2 + 256 MB Infinity Cache))", ""] + e_md
    fl = load(f"{tag}_floor_*.json"); ch = load(f"{tag}_chain_*.json"); ll = load(f"{tag}_llama_*.json")
    if fl or ch or ll:
        md += ["### Decode floor (decode_floor_bench.py, no PDL on AMD; one process per value)", ""]
        if fl:
            md.append(f"- E1 graph launch floor: {rng([d['floor']['t0_graph_us']['median'] for _, d in fl], 3)} µs per kernel "
                      f"(graph of 20), eager {rng([d['floor']['t0_eager_us']['median'] for _, d in fl], 1)} µs per call")
        if ch:
            def slope(d):
                c = {r["n"]: r["chain_us"] for r in d["chain"]}
                return (c[1600] - c[800]) / 800 if 800 in c and 1600 in c else None
            md.append(f"- E3 chain of tiny kernels in one graph: {rng([d['chain'][-1]['per_kernel_us'] for _, d in ch], 3)} µs per kernel "
                      f"at N=1600, slope N=800→1600 {rng([slope(d) for _, d in ch], 3)} µs per kernel")
        if ll:
            cells = e4_cells(ll)
            md.append("- E4 graph µs (" + "; ".join(f"b{b} {kv // 1024}k {'F' if fu else 'U'} {rng(cells[(b, kv, fu)]['graph'])}"
                                                   for b, kv, fu in sorted(cells)) + ")")
        md.append("")
    out.setdefault(tag, {}).update({"attn": a, "e2long": e})


def main():
    out, md = {}, ["# Second follow-up round (2026-12-14)", "",
                   "Generated by summarize_followup2.py from runs/followup2/ and runs/gptoss_v2/. See runs/README.md for "
                   "what changed in the scripts and why.", ""]
    e4e5(out, md); probes(out, md); sustain(out, md); gemv(out, md); gptoss(out, md); amd(out, md)
    ks = sorted(glob.glob(os.path.join(D, "kernsum", "*.csv")))
    if ks:
        md += ["## Top kernels per E4 trace", "", "`kernsum/*_kern_sum.csv`: `nsys stats --report cuda_gpu_kern_sum` over the whole "
               "report (a torch.compile trace includes Inductor's autotuning). `kernsum/*_replay_kern_sum.csv`: "
               "`kernsum_replay.py`, the timed graph replays only (the first 3 dropped).", ""] + [f"- `{os.path.basename(p)}`" for p in ks] + [""]
    open(os.path.join(D, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
    json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()
