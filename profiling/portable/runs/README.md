# decode_floor_bench runs, 2026-12-14 (UTC)

Results: [SUMMARY.md](SUMMARY.md) (tables) and `summary.json` (same numbers, machine-readable).
Rebuild both with `python ../summarize_floor_runs.py`. Raw files: one JSON per process session,
`clocks_*.csv` (nvidia-smi every 200 ms), `*_stack.txt` and `*_nvsmi_q.txt`. The `host` field in
each JSON is replaced with a placeholder (`<h100-host-a>`, `<h100-host-b>`, `<b200-host>`), as
elsewhere in this repo. Not committed: the per-session stdout logs (the repo ignores `*.log`; they
hold only progress lines and torch.compile autotune output) and the nsys reports (see item 5).

## Nodes

| tag | instance | region | driver | torch / CUDA / Triton | sessions |
|---|---|---|---|---|---|
| `h100sxm` (node A) | Lambda `gpu_1x_h100_sxm5`, default image (Ubuntu 22.04) | us-south-3 | 570.148.08 + `cuda-compat-13-0` | 2.14.1+cu130 / 13.0 / 3.8.0 | E1: 5 per clock; full: 5, one after another |
| `h100sxmB` (node B) | Lambda `gpu_1x_h100_sxm5`, `lambda-stack-24-04` image | us-south-2 | 580.105.08 | 2.15.0+cu132 / 13.2 / 3.9.0 | E1: 5 per clock; full: 5, one after another |
| `b200` | Lambda `gpu_8x_b200_sxm6`, `lambda-stack-24-04` image | australia-east-1 | 580.105.08 | 2.15.0+cu132 / 13.2 / 3.9.0 | E1: 5 per clock on GPU 0; full: 5 in parallel on GPUs 0–4 |

Node B and the B200 share one software stack, so compare those two for H100 vs B200. Node A runs
the same SKU on an older stack: it shows run-to-run and stack sensitivity (its E1 floor is 3% higher
and its eager launch about 8 µs slower). There was no B300.

Clock locks (`nvidia-smi -lgc F,F`) held on every node: the logged SM clock matched the lock during
every E1 run. The full sessions ran at default clocks, and the logs show the SM clock at its maximum
(1980 MHz H100, 1965 MHz B200) throughout, with B200 power at most 427 W of its 1000 W limit. So,
unlike the earlier B200 node (power-limited to 1237–1320 MHz), nothing was clock- or power-capped.

## Things to know before using the numbers

1. **E1 includes part of the graph launch.** The probe puts 20 kernels in a graph, so a twentieth of
   the graph launch is in each kernel's time. The E3 slope (N = 800 → 1600) removes it and comes out
   0.31–0.34 µs lower on H100 and 0.26 µs lower on B200. E3 and E5 ran at default clocks only, not locked.
2. **B200 event timing is coarse below about 20 µs.** Single-replay medians on B200 land on exact
   multiples of 2.048 µs (E2 cold rows: 10.24, 12.29, 14.34 µs...). That makes the B200 E2 points
   under about 50 MB, and the B200 below-L2 cold fit, unreliable. E1 (about 29 µs per replay), E3
   and E4 (over 700 µs per step) are not affected.
3. **The script's E2 above-L2 fit is empty on B200.** It keeps sizes above 1.5×L2 (190 MB), which
   leaves 2 points. SUMMARY.md adds a refit over sizes above 1×L2 (3 points on B200, 5 on H100).
4. **E4 `busy_us` is not in-graph kernel time.** It comes from the torch profiler on an eager step,
   and it exceeds the graph step time in several rows (up to 22% on B200). SUMMARY.md leaves it out.
   In-graph kernel time and gaps come from the nsys traces (H100 only).
5. **nsys.** Five H100 traces: `h100sxm_llama_graph` is `decode_floor_bench.py --nsys` (batch 1,
   KV 1k, unfused, 5 timed replays), and the four `h100sxmB_e4_*` traces come from `../nsys_e4.py`
   (20 timed replays each). Per-node tracing moves the kernel span between 2% below and 6% above the
   untraced step. The reports and their SQLite exports are not in the repo, because nsys writes the
   host name and IP addresses into them. `nsys_e4_summary.json` holds every number SUMMARY.md takes
   from them; the reports themselves are kept outside the repo. There is no B200 trace: nsys was not
   installed on the 24.04 image (it has no NVIDIA apt repo), and the node was terminated before that was noticed.
   `../run_floor_node.sh` now installs it from NVIDIA's apt repo.
6. **Node A's first clock file holds overlapping writes.** Early on node A, three copies of the run
   script were started by mistake. The two extra copies crashed at torch CUDA init (no compat library
   path) before running any benchmark. But their clock loggers kept appending to the same file,
   `clocks_h100sxm_phase1.csv`. The summarizer drops malformed rows and removes duplicates. Sessions
   2–5 on node A ran with one logger (`clocks_h100sxm_phase2.csv`). The extra copies ran no GPU work
   during any measurement.
7. **B200 sessions ran in parallel.** The five full sessions ran at the same time on five GPUs of
   one host, so the B200 spread across sessions also includes GPU-to-GPU variance. Eager timings may
   carry some host-CPU contention. Graph timings carry none.

Cost: about $16 of Lambda time across the three nodes plus a terminated H100 PCIe start. This is
estimated from launch and terminate times; Lambda's billing page has the exact figure.
