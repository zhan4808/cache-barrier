# decode_floor_bench results

Means over separate process sessions, ± population sd across sessions. Each session value is itself a median of CUDA-graph replays.

## Hardware and stack

| node | GPU | SMs | L2 MB | torch | CUDA | driver | power limit | sessions |
|---|---|---|---|---|---|---|---|---|
| H100 SXM node A | NVIDIA H100 80GB HBM3 | 132 | 50.0 | 2.14.1+cu130 | 13.0 | 570.148.08 | 700.00 W | 5 full, 10 E1 |
| H100 SXM node B | NVIDIA H100 80GB HBM3 | 132 | 50.0 | 2.15.0+cu132 | 13.2 | 580.105.08 | 700.00 W | 5 full, 10 E1 |
| B200 | NVIDIA B200 | 148 | 126.5 | 2.15.0+cu132 | 13.2 | 580.105.08 | 1000.00 W | 5 full, 10 E1 |

## E1: launch floor at two locked SM clocks

Same probe as measure_params.py (8x[1x64]@[64x16] fp16 bmm, 20 per graph, graph-timed). Clocks locked with `nvidia-smi -lgc F,F` on GPU 0; 5 separate processes per clock. "SM MHz in run" is the median logged clock while the GPU was busy.

| node | locked MHz | SM MHz in run | floor µs (graph) | eager µs |
|---|---|---|---|---|
| H100 SXM node A | 885 | 885 | 4.321 ± 0.005 | 29.1 ± 0.3 |
| H100 SXM node A | 1980 | 1980 | 2.248 ± 0.004 | 28.7 ± 0.3 |
| H100 SXM node B | 885 | 885 | 4.262 ± 0.006 | 21.5 ± 0.6 |
| H100 SXM node B | 1980 | 1980 | 2.187 ± 0.002 | 20.8 ± 0.4 |
| B200 | 870 | 870 | 2.729 ± 0.008 | 22.4 ± 0.4 |
| B200 | 1965 | 1965 | 1.430 ± 0.003 | 22.1 ± 0.3 |

Two-point fit floor = fixed + cycles / f_SM (using the logged clock):

| node | fixed µs | SM cycles | clock-scaled share at top clock |
|---|---|---|---|
| H100 SXM node A | 0.57 | 3318 | 75% |
| H100 SXM node B | 0.51 | 3321 | 77% |
| B200 | 0.40 | 2028 | 72% |

## E3: chain of N tiny kernels in one graph (unlocked clocks)

Per-kernel µs = graph time / N. The slope between N=800 and N=1600 removes the one-time graph launch.

| node | N=50 | N=200 | N=800 | N=1450 | N=1600 | slope 800→1600 µs/kernel | 1,450 × slope (ms) |
|---|---|---|---|---|---|---|---|
| H100 SXM node A | 2.041 ± 0.011 | 1.983 ± 0.010 | 1.941 ± 0.006 | 1.930 ± 0.005 | 1.926 ± 0.001 | 1.911 ± 0.006 | 2.77 |
| H100 SXM node B | 2.001 ± 0.012 | 1.946 ± 0.009 | 1.914 ± 0.011 | 1.905 ± 0.008 | 1.896 ± 0.000 | 1.877 ± 0.011 | 2.72 |
| B200 | 1.279 ± 0.017 | 1.196 ± 0.013 | 1.176 ± 0.012 | 1.174 ± 0.012 | 1.173 ± 0.012 | 1.171 ± 0.012 | 1.70 |

## E5: PDL (Triton, 200-kernel chain in one graph)

**Inflated (+15–30%).** In these full sessions E5 ran after E4, whose torch-profiler passes left CUPTI attached, and that slows every later CUDA-graph replay in the process. Clean E5 (separate `--only pdl` processes, same torch 2.15.0+cu132): H100 0.99–1.00 → 0.63–0.64 µs, B200 0.91–0.92 → 0.70–0.72 µs per kernel; see followup2/SUMMARY.md.

| node | no PDL µs/kernel | PDL µs/kernel | hidden |
|---|---|---|---|
| H100 SXM node A | 1.195 ± 0.003 | 0.817 ± 0.005 | 32% |
| H100 SXM node B | 1.157 ± 0.012 | 0.776 ± 0.012 | 33% |
| B200 | 1.176 ± 0.040 | 0.957 ± 0.042 | 19% |

## E2: batch-1 bf16 GEMV sweep (1–256 MB, K=4096)

Fit t = t0 + bytes/BW. "script" = the script's own fit (below 0.5×L2, above 1.5×L2, cold). On B200 the script's above-L2 window (>190 MB) holds only 2 sizes, so it returns nothing; "refit" uses sizes > 1.0×L2 instead (128, 192, 256 MB on B200; 64–256 MB on H100).

| node | below L2, cold: t0 µs / TB/s | above L2, cold (script) | above L2, cold (refit) | below L2, warm: t0 µs / TB/s |
|---|---|---|---|---|
| H100 SXM node A | 7.6 ± 0.1 / 2.44 ± 0.01 | 13.5 ± 0.6 / 3.04 ± 0.02 | 12.3 ± 0.3 / 2.98 ± 0.01 | 5.3 ± 0.0 / 6.56 ± 0.07 |
| H100 SXM node B | 7.6 ± 0.1 / 2.40 ± 0.02 | 13.7 ± 0.1 / 3.05 ± 0.00 | 12.3 ± 0.1 / 2.99 ± 0.00 | 5.2 ± 0.0 / 6.42 ± 0.04 |
| B200 | 10.7 ± 0.0 / 6.23 ± 0.00 | – (too few sizes) | 10.8 ± 0.3 / 5.04 ± 0.00 | 4.6 ± 0.1 / 12.69 ± 0.58 |

Per-size cold medians (µs), mean over sessions:

| MB | H100 SXM node A | H100 SXM node B | B200 |
|---|---|---|---|
| 1 | 8.3 | 8.3 | 10.2 |
| 2 | 8.8 | 8.8 | 10.2 |
| 4 | 9.6 | 9.5 | 12.3 |
| 8 | 10.6 | 10.6 | 12.3 |
| 12 | 12.2 | 12.2 | 12.3 |
| 16 | 14.1 | 14.1 | 14.3 |
| 24 | 18.6 | 18.7 | 14.3 |
| 32 | 21.8 | 21.8 | 16.4 |
| 48 | 27.8 | 27.7 | 18.4 |
| 64 | 33.9 | 33.8 | 22.5 |
| 96 | 46.7 | 46.8 | 32.8 |
| 128 | 57.6 | 57.5 | 36.9 |
| 192 | 79.8 | 79.8 | 51.7 |
| 256 | 101.9 | 101.7 | 63.5 |

## E4: Llama-3.2-1B-shaped decode step (16 layers, random bf16 weights)

Step µs, graph-timed ("graph") and per call without a graph ("eager"). kernels = torch profiler count on one eager step. Ideal = (weight + KV bytes) / bandwidth; gap = 1 − ideal / step. Two bandwidths: GEMV BW = what a batch-1 cuBLAS GEMV reaches above L2 on this node (E2 refit), read BW = pure-read HBM bandwidth from this folder's params_*.json (measure_params.py, earlier nodes). compiled = torch.compile(mode="max-autotune-no-cudagraphs") captured in a CUDA graph, fused projections only. The bench's own busy_us (eager profiler) is kept in summary.json but not used: it exceeds the graph step time in several rows (up to 22% on B200), so it cannot measure in-graph idle time; see the nsys section.

**Only the first row of each table (batch 1, KV 1k, unfused) is clean.** Every config's `count_kernels()` runs torch.profiler, which by default leaves CUPTI attached, and every CUDA-graph replay after that in the same process is slower by an amount that varies per process. In these sessions it was small: against the second follow-up's reruns with CUPTI detached (RunPod nodes, same SKU and torch), the later rows sit 2–6% higher on H100 node B and 3–12% on the B200, where the clean first row differs by −2% and +4%; compiled rows are within ±4%. In fresh `--only llama` processes on the RunPod nodes the same effect reached +20% to +73%. followup2/SUMMARY.md has the clean reruns of all 12 configs, and `decode_floor_bench.py` now sets `TEARDOWN_CUPTI=1` by default.

### H100 SXM node A (GEMV BW 2.98 TB/s, read BW 3.26 TB/s)

| batch | KV | proj | kernels | graph µs | eager µs | achieved TB/s | gap vs GEMV BW | gap vs read BW | compiled µs | compiled kernels | compiled gap vs GEMV BW | compiled gap vs read BW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1k | unfused | 736 | 1965 ± 2 | 7340 | 1.01 | 66% | 69% | – | – | – | – |
| 1 | 1k | fused | 688 | 1925 ± 3 | 9192 | 1.03 | 66% | 68% | 1067 ± 16 | 192 | 38% | 43% |
| 1 | 4k | unfused | 736 | 2183 ± 5 | 9844 | 0.95 | 68% | 71% | – | – | – | – |
| 1 | 4k | fused | 688 | 1985 ± 4 | 9352 | 1.05 | 65% | 68% | 1124 ± 17 | 192 | 38% | 43% |
| 8 | 1k | unfused | 736 | 2406 ± 9 | 9920 | 0.92 | 69% | 72% | – | – | – | – |
| 8 | 1k | fused | 688 | 2243 ± 5 | 9414 | 0.99 | 67% | 70% | 1230 ± 2 | 208 | 40% | 45% |
| 8 | 4k | unfused | 736 | 2650 ± 8 | 9967 | 1.14 | 62% | 65% | – | – | – | – |
| 8 | 4k | fused | 688 | 2492 ± 6 | 9463 | 1.21 | 59% | 63% | 1473 ± 3 | 208 | 31% | 37% |
| 32 | 1k | unfused | 720 | 2762 ± 6 | 9763 | 1.09 | 63% | 66% | – | – | – | – |
| 32 | 1k | fused | 672 | 2591 ± 8 | 9212 | 1.17 | 61% | 64% | 1525 ± 1 | 192 | 34% | 39% |
| 32 | 4k | unfused | 720 | 3789 ± 6 | 9789 | 1.65 | 45% | 50% | – | – | – | – |
| 32 | 4k | fused | 672 | 3613 ± 4 | 9270 | 1.73 | 42% | 47% | 2540 ± 3 | 192 | 18% | 25% |

### H100 SXM node B (GEMV BW 2.99 TB/s, read BW 3.26 TB/s)

| batch | KV | proj | kernels | graph µs | eager µs | achieved TB/s | gap vs GEMV BW | gap vs read BW | compiled µs | compiled kernels | compiled gap vs GEMV BW | compiled gap vs read BW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1k | unfused | 736 | 1917 ± 2 | 5870 | 1.03 | 65% | 68% | – | – | – | – |
| 1 | 1k | fused | 688 | 1858 ± 5 | 7277 | 1.07 | 64% | 67% | 1007 ± 8 | 192 | 34% | 40% |
| 1 | 4k | unfused | 736 | 2118 ± 5 | 7775 | 0.98 | 67% | 70% | – | – | – | – |
| 1 | 4k | fused | 688 | 1921 ± 5 | 7338 | 1.08 | 64% | 67% | 1065 ± 7 | 192 | 35% | 40% |
| 8 | 1k | unfused | 736 | 2325 ± 12 | 7824 | 0.95 | 68% | 71% | – | – | – | – |
| 8 | 1k | fused | 688 | 2163 ± 7 | 7480 | 1.02 | 66% | 69% | 1220 ± 2 | 208 | 39% | 44% |
| 8 | 4k | unfused | 736 | 2567 ± 4 | 7810 | 1.18 | 61% | 64% | – | – | – | – |
| 8 | 4k | fused | 688 | 2413 ± 3 | 7453 | 1.25 | 58% | 62% | 1462 ± 1 | 208 | 31% | 37% |
| 32 | 1k | unfused | 720 | 2684 ± 7 | 7688 | 1.13 | 62% | 66% | – | – | – | – |
| 32 | 1k | fused | 672 | 2509 ± 5 | 7309 | 1.20 | 60% | 63% | 1497 ± 4 | 192 | 33% | 38% |
| 32 | 4k | unfused | 720 | 3703 ± 11 | 7669 | 1.69 | 44% | 48% | – | – | – | – |
| 32 | 4k | fused | 672 | 3535 ± 5 | 7284 | 1.77 | 41% | 46% | 2511 ± 2 | 192 | 17% | 24% |

### B200 (GEMV BW 5.04 TB/s, read BW 6.80 TB/s)

| batch | KV | proj | kernels | graph µs | eager µs | achieved TB/s | gap vs GEMV BW | gap vs read BW | compiled µs | compiled kernels | compiled gap vs GEMV BW | compiled gap vs read BW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1k | unfused | 752 | 1648 ± 14 | 6029 | 1.20 | 76% | 82% | – | – | – | – |
| 1 | 1k | fused | 672 | 1591 ± 10 | 7273 | 1.24 | 75% | 82% | 780 ± 6 | 176 | 50% | 63% |
| 1 | 4k | unfused | 768 | 1793 ± 6 | 8419 | 1.16 | 77% | 83% | – | – | – | – |
| 1 | 4k | fused | 688 | 1621 ± 12 | 7738 | 1.28 | 75% | 81% | 810 ± 6 | 192 | 49% | 62% |
| 8 | 1k | unfused | 752 | 2046 ± 13 | 8296 | 1.08 | 79% | 84% | – | – | – | – |
| 8 | 1k | fused | 672 | 1910 ± 12 | 7651 | 1.16 | 77% | 83% | 892 ± 17 | 192 | 51% | 63% |
| 8 | 4k | unfused | 752 | 2219 ± 13 | 8300 | 1.36 | 73% | 80% | – | – | – | – |
| 8 | 4k | fused | 672 | 2082 ± 13 | 7749 | 1.45 | 71% | 79% | 1064 ± 18 | 192 | 44% | 58% |
| 32 | 1k | unfused | 752 | 2293 ± 7 | 8303 | 1.32 | 74% | 81% | – | – | – | – |
| 32 | 1k | fused | 672 | 2143 ± 8 | 7717 | 1.41 | 72% | 79% | 1107 ± 46 | 192 | 46% | 60% |
| 32 | 4k | unfused | 768 | 2790 ± 8 | 8426 | 2.24 | 56% | 67% | – | – | – | – |
| 32 | 4k | fused | 688 | 2639 ± 9 | 7906 | 2.36 | 53% | 65% | 1607 ± 44 | 208 | 23% | 43% |

## E4 in-graph kernel timing (nsys, --cuda-graph-trace=node)

Medians over the timed graph replays of each trace. span = first kernel start to last kernel end. idle = sum of positive gaps between consecutive kernels. tiny = kernels under 3 µs. Per-node tracing perturbs timing: the span lands between 2% below and 6% above the untraced step (which also includes the graph launch), so treat idle as approximate. Untraced step = this node's E4 mean (compiled column for the compiled trace); for the trace-only B200 RunPod node it is the first-round B200 node's E4 mean (same SKU, same torch 2.15.0+cu132). Those untraced steps were timed with CUPTI left attached (all but b1 KV-1k unfused: see the E4 note), so the next column gives the round-2 rerun with it detached, same SKU and torch, on a RunPod node. The b200rp traces' kernels ran longer than a round-2 trace of the same fused b1 step on another RunPod B200 (kernel sum 1448 vs 1311 µs per replay, same 672 kernels and about 110 µs of idle in both; the small elementwise kernels took 0.2–0.4 µs longer each). That node's clock log has one row, so the cause is unknown.

| node | batch | KV | proj | compiled | kernels | untraced step µs | untraced, CUPTI detached (round 2) | traced span µs | Σ kernel µs | idle µs (% span) | tiny kernels | tiny µs (% span) | median kernel µs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B200 (RunPod node, trace only) | 1 | 1k | fused | no | 672 | 1591 | 1426 | 1541 | 1448 | 109 (7.1%) | 592 | 860 (56%) | 1.34 |
| B200 (RunPod node, trace only) | 1 | 1k | fused | yes | 176 | 780 | 765 | 821 | 793 | 28 (3.4%) | 96 | 113 (14%) | 1.50 |
| B200 (RunPod node, trace only) | 1 | 1k | unfused | no | 752 | 1648 | 1585 | 1705 | 1703 | 99 (5.8%) | 624 | 928 (54%) | 1.41 |
| B200 (RunPod node, trace only) | 32 | 4k | fused | no | 688 | 2639 | 2549 | 2594 | 2499 | 112 (4.3%) | 539 | 955 (37%) | 2.08 |
| H100 SXM node A | 1 | 1k | unfused | no | 736 | 1965 | 1947 | 2075 | 2012 | 64 (3.1%) | 607 | 935 (45%) | 1.60 |
| H100 SXM node B | 1 | 1k | fused | no | 688 | 1858 | 1763 | 1839 | 1781 | 61 (3.3%) | 608 | 902 (49%) | 1.41 |
| H100 SXM node B | 1 | 1k | fused | yes | 192 | 1007 | 1046 | 992 | 975 | 17 (1.7%) | 112 | 146 (15%) | 1.82 |
| H100 SXM node B | 1 | 1k | unfused | no | 736 | 1917 | 1947 | 2029 | 1965 | 65 (3.2%) | 608 | 896 (44%) | 1.41 |
| H100 SXM node B | 32 | 4k | fused | no | 672 | 3535 | 3478 | 3496 | 3441 | 60 (1.7%) | 555 | 971 (28%) | 1.98 |

Σ kernel µs can exceed the span: consecutive graph kernels overlap slightly (next kernel starts before the previous one's end timestamp), so the sum double-counts those overlaps.

## Clocks and power during the full (unlocked) sessions

| node | GPU | SM MHz median | SM MHz p5–p95 | power W median | power W max |
|---|---|---|---|---|---|
| H100 SXM node A | 0 | 1980 | 1980–1980 | 120 | 266 |
| H100 SXM node A | 0 | 1980 | 1980–1980 | 148 | 297 |
| H100 SXM node A | 0 | 1980 | 1980–1980 | 157 | 303 |
| H100 SXM node A | 0 | 1980 | 1980–1980 | 159 | 300 |
| H100 SXM node A | 0 | 1980 | 1980–1980 | 145 | 313 |
| H100 SXM node B | 0 | 1980 | 1980–1980 | 121 | 302 |
| H100 SXM node B | 0 | 1980 | 1980–1980 | 164 | 310 |
| H100 SXM node B | 0 | 1980 | 1980–1980 | 158 | 303 |
| H100 SXM node B | 0 | 1980 | 1980–1980 | 162 | 310 |
| H100 SXM node B | 0 | 1980 | 1980–1980 | 168 | 313 |
| B200 | 0 | 1965 | 1965–1965 | 199 | 427 |
| B200 | 1 | 1965 | 1965–1965 | 197 | 414 |
| B200 | 2 | 1965 | 1965–1965 | 195 | 390 |
| B200 | 3 | 1965 | 1965–1965 | 196 | 396 |
| B200 | 4 | 1965 | 1965–1965 | 194 | 382 |
