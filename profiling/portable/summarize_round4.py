"""
summarize_round4.py: tables for round 4 (B200 EAGLE-3 at high load, 2026-12-14), written to runs/round4/SUMMARY.md and
runs/round4/summary.json. Reads runs/round4/ (or argv[1]); ties in round 3's B200 chat points from runs/round3/gptoss/.

  gptoss/<tag>_chat_<base|eagle3>_<in3072_out1024|sharegpt>_tdef_c<C>_s<K>.json   round4_b200.sh
  gptoss/<tag>_chat_cubins.txt, gptoss/<tag>_chat_<server>_server.log, gptoss/clocks_<tag>_chat.csv, <tag>_node.txt
"""
import csv, glob, json, os, re, statistics as st, sys
from collections import defaultdict
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "round4")
G, G3 = os.path.join(D, "gptoss"), os.path.join(RUNS, "round3", "gptoss")
TAG, TAG3 = "b200r4", "b200r3"
TARGET = 100.0   # tok/s per user, the token post's service level
G2 = os.path.join(RUNS, "gptoss_v2")   # round 2's B200 sweep (/v1/completions, raw prompts), tag b200rp2


def clocks(path):
    """nvidia-smi log -> [(utc datetime, sm MHz, power W)], columns found by header"""
    if not os.path.exists(path):
        return []
    rd = csv.reader(open(path))
    hdr = [h.strip() for h in next(rd, [])]
    isn = next((i for i, h in enumerate(hdr) if "clocks" in h and "sm" in h), 1)
    ipw = next((i for i, h in enumerate(hdr) if "power" in h), 2)
    pts = []
    for r in rd:
        try:
            pts.append((datetime.strptime(r[0].strip()[:19], "%Y/%m/%d %H:%M:%S"), float(r[isn].split()[0]),
                        float(r[ipw].split()[0])))
        except (IndexError, ValueError):
            pass
    return pts


def window(d, clk):
    """median SM clock and power over one bench session (its JSON's end time minus its duration)"""
    try:
        end = datetime.strptime(d["date"], "%Y%m%d-%H%M%S")
    except (KeyError, ValueError):
        return None, None
    w = [p for p in clk if end - timedelta(seconds=d["duration"]) <= p[0] <= end]
    return (st.median(p[1] for p in w), st.median(p[2] for p in w)) if w else (None, None)


CLK = clocks(os.path.join(G, f"clocks_{TAG}_chat.csv"))


def mean(v):
    v = [x for x in v if x is not None]
    return st.mean(v) if v else None


def rng(v, p=0):
    v = [x for x in v if x is not None]
    if not v:
        return "–"
    return f"{st.mean(v):,.{p}f} [{min(v):,.{p}f}–{max(v):,.{p}f}]" if len(v) > 1 else f"{v[0]:,.{p}f}"


def f(x, p=1, suf=""):
    return "–" if x is None else f"{x:,.{p}f}{suf}"


def load(gdir, tag):
    pts = defaultdict(list)
    for p in glob.glob(os.path.join(gdir, f"{tag}_chat_*_tdef_c*_s*.json")):
        m = re.match(rf"{tag}_chat_(base|eagle3)_(sharegpt|in3072_out1024)_tdef_c(\d+)_s(\d+)\.json$", os.path.basename(p))
        if m:
            pts[(m.group(2), int(m.group(3)), m.group(1))].append(json.load(open(p)))
    return pts


def rows(ds, c, clk=None):
    clk = CLK if clk is None else clk
    wins = [window(d, clk) for d in ds]
    return {"n": len(ds), "sm": [w[0] for w in wins], "power": [w[1] for w in wins],
            # output tokens per request over (wall time per request - mean TTFT): per-user speed once a request is
            # decoding, leaving out its wait for the first token (wall time per request = duration x C / completed)
            "excl_ttft": [d["total_output_tokens"] / d["completed"] / (d["duration"] * c / d["completed"] - d["mean_ttft_ms"] / 1000)
                          for d in ds if d.get("completed") and d.get("mean_ttft_ms") is not None], "completed": [d.get("completed") for d in ds],
            "out_tps": [d.get("output_throughput") for d in ds],
            "tot_tps": [d.get("total_token_throughput") for d in ds],
            "tput_c": [d["output_throughput"] / c for d in ds if d.get("output_throughput")],
            "tpot_user": [1000 / d["median_tpot_ms"] for d in ds if d.get("median_tpot_ms")],
            "ttft": [d.get("median_ttft_ms") for d in ds],
            "accept": [d.get("spec_decode_acceptance_length") for d in ds],
            "stream_cover": [d["median_e2el_ms"] / (d["duration"] * 1000 * c / d["completed"]) for d in ds
                             if d.get("median_e2el_ms") and d.get("duration") and d.get("completed")],
            "out_per_req": [d["total_output_tokens"] / d["completed"] for d in ds if d.get("completed")],
            "in_per_req": [d["total_input_tokens"] / d["completed"] for d in ds if d.get("completed")]}


def at_target(curve):
    """curve: [(per_user, out_tps, tot_tps, C)] -> linear interpolation of throughput where per-user speed = TARGET"""
    cv = sorted(curve, key=lambda x: -x[0])
    for a, b in zip(cv, cv[1:]):
        if a[0] >= TARGET >= b[0] and a[0] != b[0]:
            w = (a[0] - TARGET) / (a[0] - b[0])
            return {"out_tps": a[1] + w * (b[1] - a[1]), "tot_tps": a[2] + w * (b[2] - a[2]),
                    "users": a[3] + w * (b[3] - a[3]), "between_c": [a[3], b[3]]}
    return None


def main():
    pts, pts3 = load(G, TAG), load(G3, TAG3)
    out, md = {"points": [], "round3_tie": [], "at_100": {}}, []
    node = open(os.path.join(D, f"{TAG}_node.txt")).read().strip() if os.path.exists(os.path.join(D, f"{TAG}_node.txt")) else ""
    md += ["# Round 4: B200 EAGLE-3 at high load", "",
           "One RunPod B200 (secure cloud), `vllm/vllm-openai:v0.35.0`, gpt-oss-20b through `/v1/chat/completions` "
           "(`gptoss_vllm_bench_v2.sh <tag> chat`, as round 3 item 1), driven by `round4_b200.sh`. Base server and EAGLE-3 "
           "server (`RedHatAI/gpt-oss-20b-speculator.eagle3`, 3 speculative tokens), prefix caching off, the server's "
           "default sampling (no `--temperature`). Random 3:1 = 3072 in / 1024 out ±50% with `--ignore-eos`; ShareGPT = "
           "real conversations, requests end at EOS or 1024 tokens. 3 sessions per point, 4×C prompts per session "
           "(`--seed 10C+K`), after a 256-prompt warmup at C=256 on each server. EAGLE-3 server ran first.", "",
           "Per-user speed: random 3:1 = output tok/s ÷ C (the server's token count over the run's wall time; the "
           "client's TPOT is not valid there, see round 3's SUMMARY item 1); ShareGPT = 1000 / median TPOT, with output "
           "tok/s ÷ C beside it. Acceptance length counts the target token (1.0 = no draft accepted); on random 3:1 most "
           "tokens are generated past the end of gpt-oss's reply, so its acceptance says little about real text. "
           "Mean [min–max] over the 3 sessions; speed-up = EAGLE-3 ÷ base output tok/s at the same C.", "",
           "**Read before using the C ≥ 192 speed-ups:** above C = 128 the base server falls behind round 2's base on "
           "`/v1/completions` (table below) and on ShareGPT at C = 192 it was not GPU-bound, cause not found; see "
           "runs/README.md, round 4, notes 2–3. The 100 tok/s comparison uses base at C = 128.", ""]
    if node:
        md += ["Node: " + "; ".join(re.sub(r"\s+", " ", l.strip()) for l in node.splitlines() if l.strip()), ""]
    for data, title in (("in3072_out1024", "Random 3:1 (±50%)"), ("sharegpt", "ShareGPT")):
        cs = sorted({k[1] for k in pts if k[0] == data})
        if not cs:
            continue
        md += [f"## {title}, default sampling", "",
               "| C | server | sessions | output tok/s | total tok/s | per-user tok/s | per-user excl. TTFT | " +
               ("TPOT per-user | " if data == "sharegpt" else "") +
               "accept len | median TTFT ms | GPU W / SM MHz | EAGLE-3 speed-up |",
               "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if data == "sharegpt" else "")]
        cov = []
        for c in cs:
            r = {s: rows(pts.get((data, c, s), []), c) for s in ("base", "eagle3")}
            b, e = mean(r["base"]["out_tps"]), mean(r["eagle3"]["out_tps"])
            sp = e / b if b and e else None
            tsp = (mean(r["eagle3"]["tpot_user"]) / mean(r["base"]["tpot_user"])
                   if data == "sharegpt" and r["base"]["tpot_user"] and r["eagle3"]["tpot_user"] else None)
            for s in ("base", "eagle3"):
                if not r[s]["n"]:
                    continue
                md.append(f"| {c} | {s} | {r[s]['n']} | {rng(r[s]['out_tps'])} | {rng(r[s]['tot_tps'])} | "
                          f"{rng(r[s]['tput_c'], 1)} | {rng(r[s]['excl_ttft'], 1)} | " +
                          (f"{rng(r[s]['tpot_user'], 1)} | " if data == "sharegpt" else "") +
                          f"{rng(r[s]['accept'], 2)} | {rng(r[s]['ttft'])} | "
                          f"{f(mean(r[s]['power']), 0)} / {f(mean(r[s]['sm']), 0)} | " +
                          (f"{f(sp, 2, '×')}" + (f" (TPOT {f(tsp, 2, '×')})" if tsp else "") if s == "eagle3" else "") + " |")
                out["points"].append({"data": data, "c": c, "server": s, **r[s]})
            if data != "sharegpt":
                cov += [f"{s} C={c}: {rng(r[s]['stream_cover'], 2)}" for s in r if r[s]["stream_cover"]]
        md.append("")
        if cov:
            md += ["Stream coverage (last visible chunk ÷ request wall time; round 3 found ~0.8 at default sampling): "
                   + "; ".join(cov) + ".", ""]
        lens = [(c, s, mean(rows(pts[(data, c, s)], c)["in_per_req"]), mean(rows(pts[(data, c, s)], c)["out_per_req"]))
                for c in cs for s in ("base", "eagle3") if pts.get((data, c, s))]
        if lens:
            md += ["Tokens per request (in / out): " + "; ".join(f"{s} C={c}: {i:,.0f} / {o:,.0f}" for c, s, i, o in lens)
                   + ".", ""]

    # tie to round 3 (another B200 pod): the same points at C <= 64
    tie = []
    for data in ("in3072_out1024", "sharegpt"):
        for c in sorted({k[1] for k in pts3 if k[0] == data}):
            for s in ("base", "eagle3"):
                if pts3.get((data, c, s)):
                    r3 = rows(pts3[(data, c, s)], c)
                    r4 = rows(pts[(data, c, s)], c) if pts.get((data, c, s)) else None
                    tie.append((data, c, s, r3, r4))
    if tie:
        md += ["## Round 3's B200 points (another pod) beside this node's", "",
               "Round 3's default-sampling chat points on the B200 at C ≤ 64. Where this node ran the same point "
               "(random 3:1 at C=64) the two are side by side; the rest are round 3's alone, for the curve below.", "",
               "| data | C | server | round 3 output tok/s | round 3 per-user | round 3 accept | round 4 output tok/s | "
               "round 4 per-user | round 4 accept |", "|---|---|---|---|---|---|---|---|---|"]
        for data, c, s, r3, r4 in tie:
            k = "tput_c" if data != "sharegpt" else "tpot_user"
            md.append(f"| {'random 3:1' if data != 'sharegpt' else 'ShareGPT'} | {c} | {s} | {rng(r3['out_tps'])} | "
                      f"{rng(r3[k], 1)} | {rng(r3['accept'], 2)} | {rng(r4['out_tps']) if r4 else '–'} | "
                      f"{rng(r4[k], 1) if r4 else '–'} | {rng(r4['accept'], 2) if r4 else '–'} |")
            out["round3_tie"].append({"data": data, "c": c, "server": s, "round3": r3, "round4": r4})
        md.append("")

    # throughput at 100 tok/s per user, random 3:1 (the token post's mix), on two per-user measures
    R3 = "in3072_out1024"
    md += [f"## Throughput at {TARGET:.0f} tok/s per user (random 3:1)", "",
           "Linear interpolation between the two concurrency points whose per-user speed brackets "
           f"{TARGET:.0f}, from this node's points (C = 64–256). Two measures: output tok/s ÷ C (each request's tokens over "
           "its whole wall time, waiting for the first token included) and the same with the mean TTFT taken out.", "",
           "| per-user measure | server | bracketing C | users | output tok/s | total tok/s |", "|---|---|---|---|---|---|"]
    res = {}
    for key, lab in (("tput_c", "output tok/s ÷ C"), ("excl_ttft", "excl. TTFT")):
        res[key] = {}
        for s in ("base", "eagle3"):
            curve = []
            for c in sorted({k[1] for k in pts if k[0] == R3}):
                if pts.get((R3, c, s)):
                    r = rows(pts[(R3, c, s)], c)
                    curve.append((mean(r[key]), mean(r["out_tps"]), mean(r["tot_tps"]), c))
            a = at_target([x for x in curve if x[0] is not None])
            res[key][s] = a
            md.append(f"| {lab} | {s} | {a['between_c'] if a else 'not bracketed'} | {f(a and a['users'], 0)} | "
                      f"{f(a and a['out_tps'], 0)} | {f(a and a['tot_tps'], 0)} |")
        if res[key].get("base") and res[key].get("eagle3"):
            res[key]["gain"] = res[key]["eagle3"]["out_tps"] / res[key]["base"]["out_tps"]
    md.append("")
    for key, lab in (("tput_c", "output tok/s ÷ C"), ("excl_ttft", "excl. TTFT")):
        if res[key].get("gain"):
            md.append(f"EAGLE-3 gain at {TARGET:.0f} tok/s per user ({lab}): **{res[key]['gain']:.2f}×** output tok/s "
                      f"({res[key]['eagle3']['users']:.0f} vs {res[key]['base']['users']:.0f} users).  ")
    md.append("")
    out["at_100"] = res

    # base on the chat endpoint (this round) vs base on /v1/completions (round 2's B200 sweep, b200rp2)
    clk2 = clocks(os.path.join(G2, "clocks_b200rp2.csv"))
    r2 = defaultdict(list)
    for p in glob.glob(os.path.join(G2, "b200rp2_base_in3072_out1024_c*_s*.json")):
        m = re.match(r"b200rp2_base_in3072_out1024_c(\d+)_s\d+\.json$", os.path.basename(p))
        if m:
            r2[int(m.group(1))].append(json.load(open(p)))
    cs = sorted(c for c in r2 if pts.get((R3, c, "base")))
    if cs:
        md += ["## Base server: chat endpoint (this round) vs completions endpoint (round 2)", "",
               "Round 2's B200 (`b200rp2`, another RunPod pod, same image and 1000 W limit) ran the same random 3:1 "
               "points through `/v1/completions` with raw prompts, 3 sessions each. GPU power and SM clock are medians "
               "over each session.", "",
               "| C | round 2 output tok/s | round 2 median TTFT ms | round 2 W / MHz | round 4 output tok/s | "
               "round 4 median TTFT ms | round 4 W / MHz |", "|---|---|---|---|---|---|---|"]
        for c in cs:
            a, b4 = rows(r2[c], c, clk2), rows(pts[(R3, c, "base")], c)
            md.append(f"| {c} | {rng(a['out_tps'])} | {rng(a['ttft'])} | {f(mean(a['power']), 0)} / {f(mean(a['sm']), 0)} | "
                      f"{rng(b4['out_tps'])} | {rng(b4['ttft'])} | {f(mean(b4['power']), 0)} / {f(mean(b4['sm']), 0)} |")
            out.setdefault("base_vs_round2", []).append({"c": c, "round2": a, "round4": b4})
        md.append("")

    # lazy compiles, server limits, clocks
    md += ["", "## Checks", ""]
    cub = os.path.join(G, f"{TAG}_chat_cubins.txt")
    if os.path.exists(cub):
        L = [l.split() for l in open(cub) if l.strip()]
        by = defaultdict(list)
        for l in L:
            by[l[1]].append(int(l[-1]))
        md += ["Triton cache cubins after each session: " +
               "; ".join(f"{s}: {v[0]} after the first, {v[-1]} after the last ({len(v)} sessions)" for s, v in by.items()) + "."]
        out["cubins"] = by
        # a poller (started from outside the driver at 21:49 UTC, during the first server's start) counted cubins under
        # both ~/.triton and ~/.cache (vLLM's torch.compile cache, where round 3's H100 compiles landed) once a minute
        pp = os.path.join(G, f"{TAG}_cubins_poll.txt")
        if os.path.exists(pp):
            P = [(l.split()[0], int(l.split()[1])) for l in open(pp) if len(l.split()) >= 2 and l.split()[1].isdigit()]
            for s in by:
                ts = [l[0] for l in L if l[1] == s]
                inside = [n for t, n in P if ts[0] <= t <= ts[-1]]
                before = [n for t, n in P if t < ts[0]]
                if inside:
                    md.append(f"Cubins under ~/.triton and ~/.cache (polled each minute), {s} server: {inside[0]} at the "
                              f"first poll inside its sessions, {inside[-1]} at the last ({len(inside)} polls); "
                              f"{before[-1] if before else '?'} at the last poll before them.")
                    out.setdefault("cubins_poll", {})[s] = {"before": before[-1] if before else None,
                                                             "during": [inside[0], inside[-1]], "polls": len(inside)}
    for s in ("eagle3", "base"):
        lp = os.path.join(G, f"{TAG}_chat_{s}_server.log")
        if os.path.exists(lp):
            txt = open(lp, errors="replace").read()
            # the server's 10 s stats lines: requests running and waiting, KV cache use
            run = [int(x) for x in re.findall(r"Running: (\d+) reqs", txt)]
            wait = [int(x) for x in re.findall(r"Waiting: (\d+) reqs", txt)]
            kvu = [float(x) for x in re.findall(r"GPU KV cache usage: ([\d.]+)%", txt)]
            kvs = re.findall(r"KV cache size: ([\d,]+) tokens", txt)
            mbt = sorted(set(re.findall(r"max_num_batched_tokens=(\d+)", txt)))
            pre = len(re.findall(r"[Pp]reempt", txt))
            md.append(f"{s} server: max requests running at once {max(run) if run else '?'}, max waiting "
                      f"{max(wait) if wait else '?'}, peak KV cache use {max(kvu) if kvu else '?'}% of "
                      f"{kvs[0] if kvs else '?'} tokens, max_num_batched_tokens {', '.join(mbt) or '?'}, "
                      f"preemption mentions {pre}.")
            out[f"{s}_server"] = {"max_running": max(run) if run else None, "max_waiting": max(wait) if wait else None,
                                  "kv_peak_pct": max(kvu) if kvu else None, "kv_tokens": kvs[0] if kvs else None,
                                  "max_num_batched_tokens": mbt, "preempt_mentions": pre}
    ck = os.path.join(G, f"clocks_{TAG}_chat.csv")
    if os.path.exists(ck):
        sm, pw = [], []
        rd = csv.reader(open(ck))
        hdr = [h.strip() for h in next(rd, [])]
        isn = next((i for i, h in enumerate(hdr) if "clocks" in h and "sm" in h), 1)
        ipw = next((i for i, h in enumerate(hdr) if "power" in h), 2)
        for row in rd:
            try:
                a, b = float(row[isn].split()[0]), float(row[ipw].split()[0])
            except (IndexError, ValueError):
                continue
            if b > 300:   # under load
                sm.append(a); pw.append(b)
        if sm:
            md.append(f"Under load (power > 300 W, {len(sm)} samples): SM clock median {st.median(sm):.0f} MHz, "
                      f"power median {st.median(pw):.0f} W, max {max(pw):.0f} W.")
            out["clocks"] = {"sm_median": st.median(sm), "power_median": st.median(pw), "power_max": max(pw), "n": len(sm)}
    md.append("")
    open(os.path.join(D, "SUMMARY.md"), "w").write("\n".join(md))
    json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()
