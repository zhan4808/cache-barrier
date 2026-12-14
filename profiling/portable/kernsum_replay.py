"""Top kernels by time inside the timed CUDA-graph replays of each E4 nsys trace.

nsys stats --report cuda_gpu_kern_sum sums the whole report, which for a torch.compile trace includes
Inductor's autotuning and the warmup replays. This keeps only what summarize_floor_runs.py measures:
in-graph kernels (graphNodeId set), grouped per replay by the cudaGraphLaunch correlationId, with the
first 3 replays (graph_time_us warmups) dropped. Columns: share of replay kernel time, total over the
timed replays, instances per replay, per-replay us, avg/median/min/max kernel us.
    python kernsum_replay.py <out_dir> <trace>.sqlite [...]
    KERNELS=672 python kernsum_replay.py ...   keep only replays with exactly that many kernels (one graph
                                               of several in a trace, e.g. the fused b1 step in e4_variance_probe)
"""
import csv, os, sqlite3, statistics as st, sys


def one(path, out_dir, top=20):
    c = sqlite3.connect(path)
    rows = c.execute("select k.correlationId, k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                     "join StringIds s on s.id = coalesce(k.demangledName, k.shortName) "
                     "where k.graphNodeId is not null order by k.start").fetchall()
    groups = {}
    for cid, s, e, n in rows:
        groups.setdefault(cid, []).append((s, e, n))
    reps = sorted(groups.values(), key=lambda v: v[0][0])
    if os.environ.get("KERNELS"):
        reps = [v for v in reps if len(v) == int(os.environ["KERNELS"])]
    reps = reps[3:]
    by = {}
    for v in reps:
        for s, e, n in v:
            by.setdefault(n, []).append((e - s) / 1e3)
    total = sum(sum(d) for d in by.values())
    nrep = len(reps)
    out = sorted(by.items(), key=lambda kv: -sum(kv[1]))[:top]
    name = os.path.basename(path)[:-7]
    dst = os.path.join(out_dir, f"{name}_replay_kern_sum.csv")
    with open(dst, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Time (%)", "Total over timed replays (us)", "Replays", "Instances per replay", "Per replay (us)",
                    "Avg (us)", "Med (us)", "Min (us)", "Max (us)", "Name"])
        for n, d in out:
            w.writerow([f"{100 * sum(d) / total:.1f}", f"{sum(d):.1f}", nrep, f"{len(d) / nrep:g}", f"{sum(d) / nrep:.2f}",
                        f"{st.mean(d):.3f}", f"{st.median(d):.3f}", f"{min(d):.3f}", f"{max(d):.3f}", n])
    return name, nrep, total / nrep, dst


if __name__ == "__main__":
    od = sys.argv[1]; os.makedirs(od, exist_ok=True)
    for p in sys.argv[2:]:
        name, nrep, per, dst = one(p, od)
        print(f"{name}: {nrep} timed replays, {per:.0f} us of kernel time per replay -> {dst}")
