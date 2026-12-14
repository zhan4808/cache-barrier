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
   from them; the reports themselves are kept outside the repo. This round has no B200 trace: nsys was not
   installed on the 24.04 image (it has no NVIDIA apt repo), and the node was terminated before that was noticed.
   `../run_floor_node.sh` now installs it, and the follow-up below adds a B200 trace (`b200rp_*` rows).
6. **Node A's first clock file holds overlapping writes.** Early on node A, three copies of the run
   script were started by mistake. The two extra copies crashed at torch CUDA init (no compat library
   path) before running any benchmark. But their clock loggers kept appending to the same file,
   `clocks_h100sxm_phase1.csv`. The summarizer drops malformed rows and removes duplicates. Sessions
   2–5 on node A ran with one logger (`clocks_h100sxm_phase2.csv`). The extra copies ran no GPU work
   during any measurement.
7. **B200 sessions ran in parallel.** The five full sessions ran at the same time on five GPUs of
   one host, so the B200 spread across sessions also includes GPU-to-GPU variance. Eager timings may
   carry some host-CPU contention. Graph timings carry none.
8. **E4 after its first config, and E5, are inflated (found in the second follow-up, below).** E4's
   `count_kernels()` runs `torch.profiler`, which by default leaves CUPTI attached, and from then on every
   CUDA-graph replay in the process is slower by an amount that differs per process. In these sessions E4's
   first config (batch 1, KV 1k, unfused) is clean, and every later E4 row (compiled ones included) and
   every E5 (it runs after E4) is affected. E1, E2 and E3 run before E4 and are not. Clean reruns, and
   `decode_floor_bench.py` now detaches CUPTI by default: see [followup2/SUMMARY.md](followup2/SUMMARY.md).

Cost: about $16 of Lambda time across the three nodes plus a terminated H100 PCIe start. This is
estimated from launch and terminate times; Lambda's billing page has the exact figure.

## Follow-up runs, 2026-12-14 (UTC)

Results: [EXTRA_SUMMARY.md](EXTRA_SUMMARY.md) and `extra_summary.json` (rebuild with
`python ../summarize_megakernel.py && python ../summarize_extra_runs.py`), plus the B200 rows added to the
nsys table in [SUMMARY.md](SUMMARY.md) (`python ../summarize_floor_runs.py`).

| what | script | node | files |
|---|---|---|---|
| attention vs spec peak and own GEMM, sustained clocks | `../attn_peak_bench.py`, `../sustain_clock.py` via `../attn_node.sh` / `../amd_attn_node.sh` | H100 SXM (Lambda), B200 (RunPod), MI350X (RunPod) | `attn_<tag>_<i>.json` (+ `_clocks.jsonl`), `attn_<tag>_fa3_<i>.json`, `<tag>_sustain_<i>.json`, `attn_<tag>_stack.txt` |
| long-window E2 and pure-read bandwidth | `../e2_long.py` | H100 SXM (Lambda), B200 (RunPod) | `<tag>_e2long_<i>.json` |
| B200 nsys trace of E4 | `../nsys_e4.py` via `ONLY_NSYS=1 ../run_floor_node.sh` | B200 (RunPod) | `nsys_e4_summary.json` (rows `b200rp_*`), `b200rp_stack.txt`, `clocks_b200rp.csv` |
| open megakernels next to E4/E5 | `../mk_node.sh` | H100 SXM (Lambda), B200 (RunPod) | `megakernel/` |
| gpt-oss-20b throughput vs per-user speed | `../gptoss_vllm_bench.sh` | H100 SXM (RunPod) | `gptoss/` |

### Nodes

| tag | instance | driver | stack |
|---|---|---|---|
| `h100sxm` (attention, E2, megakernels) | Lambda `gpu_1x_h100_sxm5`, `lambda-stack-24-04`, us-south-2 | 580.105.08 | torch 2.15.0+cu132, flash-attn-4 4.0.0b43, FA3 3.0.1 built from flash-attention/hopper (forward, hdim 128, BF16 only) |
| `b200` / `b200rp` (attention, E2, trace, megakernels) | RunPod secure cloud, 1x B200, `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` container | 595.112.13 | own venv: torch 2.15.0+cu132 (same as the first round's `h100sxmB`/`b200`), flash-attn-4 4.0.0b43 |
| `mi350x` (attention) | RunPod secure cloud, 1x MI350X (`AMD Instinct MI350 OAM`, 1000 W) | ROCm 10.2 | `rocm/vllm:latest` pushed 2026-11-20: torch 2.14.0+rocm10.2.0, amd-aiter 0.1.24.post1 |
| `h100sxm_runpod` (gpt-oss-20b) | RunPod secure cloud, 1x H100 SXM, `vllm/vllm-openai:latest` | 595.112.07 | vLLM 0.35.0, torch 2.14.0+cu132 |

No MI300X and no MI355X: RunPod had no MI300X capacity for the whole session (a poller retried every
30 s), and it lists MI350X but not MI355X. The MI350X is the air-cooled CDNA4 part, same gfx950 die as
the MI355X at lower clocks and power; its spec in `attn_peak_bench.py` is 2306.9 dense BF16 TFLOPS.

### Things to know before using the numbers

1. **Clocks were not locked for the attention runs, on purpose:** the point is the clock each chip
   sustains under each kernel. The per-row clock in `attn_*.json` comes from windows under a second
   (amd-smi samples about 3 times a second), so many rows have no or idle samples. Use
   `<tag>_sustain_<i>.json`: 30 s of back-to-back BF16 GEMM (8192³) then 30 s of attention
   (B16 H16 S8192 D128, non-causal), median clock over each window.
2. **Every chip runs well under its maximum clock under sustained GEMM.** The B200 holds about
   1230 MHz at about 990 W of its 1000 W limit (max 1965 MHz), the MI350X about 1360 MHz (max 2200 MHz)
   and the H100 about 1380 MHz (max 1980 MHz). The sustained attention pass uses the first backend
   found in the order aiter, FA3, FA4, so on the B200 it is FA4, which is slower there than torch SDPA
   (cuDNN) in the sweep. Decode (E4) is memory-bound and ran at full clock in the first round.
3. **FA3 vs FA4 on H100:** FA3 sessions are separate processes restricted to the `fa3` backend;
   they share the tag `h100sxm` with the FA4/SDPA sessions, so its GEMM median is over all 10.
4. **AMD backends.** `aiter_fa` is AMD's aiter `flash_attn_func` (the asm v3 forward for hdim 128 on
   gfx950). `flash_attn` on that image is the ROCm flash-attention build that ships in it. PyPI's
   `aiter` is an unrelated package (async iterators); aiter comes as `amd-aiter` in AMD's images. It
   would not build from source on the `rocm/pytorch:latest` image (ROCm 10.2 from pip wheels, no ROCm
   version file), so the AMD runs use the `rocm/vllm` image, which ships it prebuilt. HipKittens and
   MoonMath were not built.
5. **E2 long window.** Each point is one CUDA graph of at least 64 GEMVs rotating through copies of the
   weight whose total is at least 3x L2, and the window is far above the B200's 2.048 µs event-timer
   step. Above L2 the fit is clean (B200 6.55 TB/s, H100 2.94 TB/s). Below L2 the rotation does not
   fully defeat the cache (the B200 below-L2 fit gives 7.96 TB/s, above its pure-read bandwidth), so
   treat the below-L2 fit as an upper bound. Pure read is a Triton streaming-read kernel at 0.5–4 GiB,
   with a differential slope between the smallest and largest size.
6. **Megakernels.** Hazy's numbers average 255 decode steps of a 256-token generation with a ~40-token
   prompt, so the context grows from ~40 to ~300 tokens; E4 uses a fixed 1k KV cache. Hazy also runs the
   LM head (128256 x 2048, +501 MiB per step), which E4's `Llama1BDecode` leaves out, so compare
   effective TB/s, not step time. On the B200 container the Megakernels Makefile could not find
   `python3-config`, so the extension came out as `mk_llama` without its `.cpython-312-...so` suffix; it
   was copied to the suffixed name and imported fine. **MPK was not measured.** Mirage's `mpk` branch
   (12b0502c) has no working Llama-1B path, so the attempt used Qwen3-0.6B: on H100 its Hopper
   paged-attention task fails to transpile (`megakernel/h100sxm_mpk_*.log`), and on the B200 container
   the build failed in the Rust `pyo3-build-config` step (it ran a Python that could not find its
   standard library). The PyTorch baseline of that demo ran on H100 only.
   **No same-node E4/E5 on the B200.** Those reruns were discarded because the fused-QKV step spread from
   2043 to 2574 µs against 1541 µs in the trace on the same node, which was put down to a second copy of the
   run script overlapping on the GPU. That explanation was wrong: the second follow-up reproduced the same
   spread on a clean node and traced it to the torch profiler leaving CUPTI attached (first section, item 8).
   The megakernel table now takes E4 from the second follow-up's reruns with CUPTI detached (a RunPod B200
   and H100, same torch 2.15.0+cu132) and E5 from separate `--only pdl` processes. Hazy's B200 numbers are clean: three separate sets of three
   runs, including one with nothing else on the GPU, all give 172.0–172.1 ms per 256-token generation.
   Hazy's own `mode=torch` path is eager and CPU-bound and varies by about ±6% between runs.
7. **gpt-oss-20b.** `vllm bench serve`, random data with `--ignore-eos`, input:output 3072:1024 and
   8192:1024, 3x concurrency prompts per point. **These ran with vLLM's prefix caching on (its default) and
   `--seed 0` at every point.** With a fixed seed and fixed lengths, vLLM's random dataset gives prompt i the
   same tokens whatever the prompt count, so each point began with prompts the server had already cached.
   The second follow-up's A/B (`gptoss_v2/ab/`, item 3 there) found these per-user speeds within 7% of a cache-off
   rerun with the same client settings up to C=48 and 11% higher at C=64, while their TTFT is far lower than
   without caching; use `gptoss_v2/` for TTFT. Per-user speed is 1000 / median TPOT, which leaves out
   time to first token. The GPU throughput at 50 and 100 tok/s per user is linearly interpolated
   between the two concurrency points that bracket it.
8. **Hosts.** Same redaction as above: `host` is `<redacted>`, `<h100-host-c>` or `<b200-host-rp>`; the
   AMD board serial is removed from `attn_mi350x_stack.txt`; the B200 nsys reports are kept outside the repo.

Cost: about $10 on RunPod at list price (B200 43 min at $8.99/h, H100 27 min at $4.39/h, MI350X 16 min
at $5.49/h) and about one H100-hour on Lambda (the attention H100 for 43 min, plus 16 min for an H100 that
never left "booting" and was terminated). Durations are from launch and terminate times; the providers'
billing pages have the exact figures.

## Second follow-up, 2026-12-14 (UTC)

Results: [followup2/SUMMARY.md](followup2/SUMMARY.md) and `followup2/summary.json` (rebuild with
`python ../summarize_followup2.py`). SUMMARY.md, EXTRA_SUMMARY.md and megakernel/SUMMARY.md were rebuilt too:
their E4/E5 notes and the megakernel table now use this round's clean reruns.

| what | script | node | files |
|---|---|---|---|
| E5 and E4, one fresh process each, 3 each | `../decode_floor_bench.py --only pdl --pdl` / `--only llama` via `../nvidia_followup_node.sh` | B200, H100 | `followup2/<tag>_E5_fresh_<i>.json`, `<tag>_E4_fresh_<i>.json` |
| why the fused E4 step varied | `../e4_variance_probe.py` | B200, H100, MI350X | `followup2/<tag>_e4probe_<mode>_<i>.json`, `clocks_<tag>_probe.csv` |
| E4 again with CUPTI detached, plus full sessions | `../decode_floor_bench.py` (now `TEARDOWN_CUPTI=1` by default) | B200, H100 | `followup2/<tag>_E4_fixed_<i>.json`, `<tag>_full_fixed_1.json`, `<tag>_full_noteardown_1.json` (H100) |
| sustained GEMM then attention, cuDNN and FA4 | `../sustain_clock.py --backend` | B200 | `followup2/b200rp2_sustain_<backend>_<i>.json` (+ `_clocks.jsonl`), `clocks_b200rp2.csv` |
| Llama-1B projection GEMVs | `../gemv_shapes.py` | B200, H100, MI350X | `followup2/<tag>_gemvshapes_<i>.json` |
| gpt-oss-20b, caching off | `../gptoss_vllm_bench_v2.sh` (`<tag> lowc` adds C=1 and 4) | B200, H100 | `gptoss_v2/<tag>_<server>_<data>_c<C>_s<K>.json`, `<tag>_*server.log`, `<tag>_stack.txt`, `<tag>_spec_method.txt` |
| round-1 gpt-oss settings, caching on vs off | `../gptoss_ab.sh` | H100 | `gptoss_v2/ab/` |
| gpt-oss reruns on fresh servers (see item 10) | same client settings as `gptoss_vllm_bench_v2.sh` | H100 | `gptoss_v2/warm/`, `gptoss_v2/recheck/` |
| MI350X: attention, sustained clocks with power, E2, GEMVs, E1/E3/E4 | `../amd_followup_node.sh`, `../amd_power_log.py` | MI350X | `followup2/attn_mi350x2_*`, `mi350x2_*`, `clocks_mi350x2.csv` |
| top kernels per E4 trace | `nsys stats --report cuda_gpu_kern_sum`; `../kernsum_replay.py` | no GPU (nsys on the H100 pod) | `followup2/kernsum/` |

### Nodes

| tag | instance | driver | stack |
|---|---|---|---|
| `b200rp2` | RunPod secure cloud, 1x B200, `vllm/vllm-openai:latest` container | 595.112.13 | bench venv: torch 2.15.0+cu132, Triton 3.9.0, flash-attn-4 4.0.0b43; image: vLLM 0.35.0, torch 2.14.0+cu132 |
| `h100v2` | RunPod secure cloud, 1x H100 SXM, same image | 595.112.07 | same as `b200rp2` |
| `mi350x2` | RunPod secure cloud, 1x MI350X (`AMD Instinct MI350 OAM`, 1000 W) | ROCm 10.2 | `rocm/vllm:latest`: torch 2.14.0+rocm10.2.0, amd-aiter |

RunPod still listed no MI355X. The bench venv uses the same torch as the first round's `h100sxmB` and `b200`
nodes and the first follow-up's `b200rp`.

### Things to know before using the numbers

1. **The torch profiler was inflating E4 and E5.** In fresh `--only llama` processes the fused b1 KV-1k
   step took 1932, 2471 and 2294 µs on the B200 while the unfused one took 1585 µs in all three; the
   same model alone took 1425 µs. The node's clock log shows the SM clock at 1965 MHz and power at 233–457 W
   for the whole E4 period, so clocks and power are ruled out. `e4_variance_probe.py` then rebuilt
   different histories before the fused model: allocation order and the L2-flush buffer made no difference,
   and one `torch.profiler` session on a single tiny op was enough to slow every later CUDA-graph replay
   (B200: 2298, 2300, 1808 µs; H100: 2120–2131 µs against 1758–1763 alone). With `TEARDOWN_CUPTI=1` Kineto
   detaches CUPTI when the profiler stops, and the same probe ran at 1428–1431 µs (H100: 1759–1764). Under
   nsys (no torch profiler) the B200 fused step ran at 1412–1426 µs with the same 672 kernels, kernel time
   1311–1323 µs and about 110 µs of idle per replay; the H100 trace (688 kernels) has a 1853–1859 µs span,
   1794–1801 µs of kernels and about 60 µs idle. So the GPU work is
   unchanged; while CUPTI stays attached each graph kernel costs more. `decode_floor_bench.py`
   now sets `TEARDOWN_CUPTI=1` unless it is given `TEARDOWN_CUPTI=0`. On the MI350X (ROCm) the profiler has
   no such effect (2354–2360 µs either way).
   On the H100, one full session each way on the same node and stack: with CUPTI left attached the fused b1
   step is 2125 µs (1765 detached) and E5 is 1.432 → 1.064 µs per kernel (0.990 → 0.631 detached), while E1
   and E3, which run before E4, match.
   **What this changes:** in every earlier `decode_floor_bench.py` session, only the first E4 config is clean.
   The rest of E4 (compiled included) and any E5 after E4 are inflated by a per-process amount, which is
   why the first round's B200 same-node reruns varied (see the first follow-up, item 6). In the first round's
   full sessions the E4 inflation was small (2–12% against these reruns, compiled within ±4%), and E5 was
   15–30% high. E1–E3,
   attention, sustained clocks, E2 long window, GEMVs, megakernels, gpt-oss and all AMD results never ran
   after a profiler pass in the same process and are not affected.
2. **Clocks cannot be locked on RunPod.** `nvidia-smi -lgc` fails in the container ("The current user does
   not have permission to change clocks"), so the locked-clock attention pass was skipped
   (`<tag>_clock_lock.txt`). A Lambda run for it was judged not worth it.
3. **gpt-oss: prefix caching.** The first attempt of this sweep repeated three sessions per point with the
   same seed, and vLLM's automatic prefix caching served sessions 2 and 3 from cache. On the H100 at C=8,
   session 1 ran at 104 tok/s per user and the cached sessions at 183. Those results were discarded (kept
   outside the repo). Every server now runs `--no-enable-prefix-caching`, session K at concurrency C uses
   `--seed 10C+K`, and the warm-up uses its own seed (99999). Sessions now agree within about 2% on the B200.
   `gptoss_v2/ab/` reruns round 1's exact client settings on the H100 with caching on (round 1's
   configuration) and then off. Caching changes TTFT a lot (C=8–64: 69–178 ms on, 302–1081 ms off) but per-user
   speed little: within 6% either way up to C=32, and 9–16% faster with caching at C=48–64. Round 1's per-user
   speeds reproduce within about 8%. So round 1's per-user numbers stand for its workload, and its TTFT does not.
   **The workload matters more than caching.** Round 1 used fixed 3072-in, 1024-out requests: each wave of C
   requests prefills together and then decodes with no prefill in between. This round draws lengths ±50%
   (`--random-range-ratio 0.5`), so requests finish at different times and new prefills land in the middle of
   other requests' decode. On the H100 with caching off, per-user speed drops from 190.5 / 153.4 / 123.0 / 88.6
   tok/s (fixed lengths, C = 8 / 16 / 32 / 64) to 174 / 137 / 110 / 79 (varied lengths, fresh server; see
   item 10), 8–11% lower. Round 1 had no B200 gpt-oss sweep to compare with.
4. **gpt-oss backends differ by chip** (from the server logs). B200: FlashInfer attention (trtllm-gen
   decode), `TrtLlmMxfp4ExpertsMonolithic` MoE (native FP4), chunked prefill of 16384 tokens. H100:
   FLASH_ATTN, `OAITritonMxfp4ExpertsMonolithic` MoE (Triton, MXFP4 converted in software), chunked prefill
   of 8192 tokens. So the H100's prefill takes longer and interferes more with decode, which shows up as
   higher TTFT.
5. **Speculative decoding:** EAGLE-3 with `RedHatAI/gpt-oss-20b-speculator.eagle3`, 3 speculative tokens. It
   loaded on both chips, so the n-gram fallback never ran. `vllm bench serve` no longer sends temperature 0,
   so the server's default sampling applies. On random-token prompts almost no draft is accepted
   (acceptance length about 1.2, counting the target token) and spec is slower than the base server. On
   ShareGPT it accepts more (B200: 1.44). Read the random-data spec rows as overhead, not speed-up.
6. **AMD.** The E2 rotation, GEMV rotation and L2 flush on ROCm are sized past L2 plus the 256 MB
   Infinity Cache (`LLC_MB` overrides it). `amd-smi metric --csv` reported power as N/A, so
   `amd_power_log.py` reads socket power, the energy counter, and GFX/MEM clocks from the amdsmi Python
   library every 0.5 s. Every GEMM and attention phase of the three sustained runs has 59–61 power rows.
   Both phases sit at the 1000 W cap (median socket power 1000 W, energy counter 1001–1003 W). The
   attention sweep ran after a separate TunableOp warm-up session filled the tuning table
   (`attn_mi350x2_warm.json`, `mi350x2_tunableop0.csv`).
7. **Sustained attention on the B200** used `--backend torch_sdpa` (cuDNN
   `sm100_flash_fprop`, from the stack probe) and `--backend fa4_cute` in separate processes. Both hold the
   1000 W cap (power from `clocks_b200rp2.csv` over each phase).
8. **Kernel sums.** `kernsum/<trace>_cuda_gpu_kern_sum.csv` is nsys's own report over the whole trace. For a
   torch.compile trace that includes Inductor's autotuning, so the B200 compiled report lists about 1,700
   instances per kernel. `kernsum/<trace>_replay_kern_sum.csv` (`kernsum_replay.py`) keeps only the timed graph
   replays. The `b200rp2_probe_*` replay sums come from this round's B200 traces of the fused step. The first
   follow-up's `b200rp` traces show the same kernels but longer kernel times: fused 1448 vs 1311 µs per replay,
   unfused 1703 µs per replay vs a 1585 µs untraced step. That node's clock log has one row, so the cause is
   unknown; use this round's traces for B200 in-graph times. On the H100 the traces agree across nodes: the
   first round's node-B fused trace has 1780 µs of kernels per replay (688 kernels) and this round's
   `h100v2_probe_*` traces 1794–1801 µs; the `h100sxmB_e4_*` replay sums are unfused 1965, compiled 975 and
   b32 KV-4k fused 3440 µs. The nsys reports and SQLite exports are kept outside the repo.
9. **Hosts.** `host` in each JSON is `<redacted>`, `<b200-host-rp2>`, `<h100-host-rp2>` or `<amd-host-rp2>`.
   IP addresses and the AMD board serial are removed from the text files.
10. **Use the H100 gpt-oss reruns, not the main sweep, for 3:1 random data.** The main sweep's random 3:1
   points on `h100v2` ran slower than the same client settings and seeds on fresh servers at the end of the
   session: C=8 103–142 tok/s per user with 437–840 ms TTFT (rerun twice: 173–176, 81–95 ms), C=16 100–116
   (rerun 135–140), C=32 99–103 (109–110), and C=64 to 192 9–15% lower. Its EAGLE-3 3:1 points were slow the same
   way (C=4: 149 vs 177 tok/s, TTFT 810 vs 90 ms). Its 8:1 and ShareGPT points, run on the same servers
   between those, match their reruns within about 6%. During the slow C=8 sessions the GPU held 1980 MHz but
   drew 130–145 W for long stretches, and the server log shows it running 6–8 requests at 560–1090 generated
   tok/s, against 1270–1380 in the rerun. Ruled out: prefix caching (off everywhere), server warm-up (the C=8
   rerun ran the same prompts twice and got the same speed both times), the nsys exports (finished 23 minutes
   before), and the node script's 500 ms nvidia-smi logger (alternated on and off at C=32 on one server: 109.0
   and 107.5 tok/s with it, 109.7 without). vLLM's server log shows Triton MoE routing kernels compiled
   lazily during serving on the H100, and the session they landed in ran 17% slower (90.9 vs 109.7 tok/s),
   but the main sweep's last compile came 9 s into its first C=8 session, and the slowdown lasted through
   C=16 and beyond. The cause is not known. The reruns are in
   `gptoss_v2/warm/` (C=8) and `gptoss_v2/recheck/` (the rest; servers warmed with 128 prompts at C=32), and
   SUMMARY.md shows both side by side. The B200's sessions agree within about 2% and were not rerun.
11. **Cost.** RunPod, this round: about $28.73 (B200, H100 SXM and MI350X pods). All three pods are
   terminated.

## Third follow-up (round 3), 2026-12-14 (UTC)

Results: [round3/SUMMARY.md](round3/SUMMARY.md) and `round3/summary.json` (rebuild with
`python ../summarize_round3.py`). Logs are committed this round (`git add -f`, as round 2's server logs were).

| what | script | node | files |
|---|---|---|---|
| 1. gpt-oss-20b through the chat endpoint: base, EAGLE-3, n-gram, temperature 0 and default | `../gptoss_vllm_bench_v2.sh <tag> chat` | B200, H100 | `round3/gptoss/<tag>_chat_<server>_<data>_<t0\|tdef>_c<C>_s<K>.json`, `<tag>_chat_*_server.log` |
| 2. gpt-oss-20b random 3:1 at C=64/128/192, 3 sessions | `../gptoss_vllm_bench_v2.sh <tag> hic` | H100 | `round3/gptoss/h100r3_base_hic_*`, `h100r3b_base_hic_*`, `h100r3b_hic_driver.log`, `clocks_h100r3b_hic.csv` |
| 3a. E4 Llama-1B step with torch SDPA vs FlashInfer decode; nsys of each fused b1 KV-1k step | `../decode_floor_bench.py --only llama --attn <a> --e4 ...`, `../nsys_e4.py --attn`, `../kernsum_replay.py` | B200, H100 | `round3/<tag>_E4_<attn>_<i>.json`, `round3/kernsum/`, `<tag>_kernsum.log` |
| 3b. cold GEMV at the four Llama-1B shapes: cuBLAS vs a tuned Triton GEMV | `../gemv_splitk.py` | B200, H100 | `round3/<tag>_gemvsplitk_<i>.json` |
| 4. MI350X: 30 s GEMM then 30 s attention with power, CK fmha vs aiter; E5 | `../round3_amd_node.sh` (`../sustain_clock.py`, `../amd_power_log.py`) | MI350X | `round3/mi350x3_*`, `clocks_mi350x3.csv` |
| 5. Llama-3.2-1B in vLLM (and SGLang) at one user; nsys of vLLM's decode steps | `../llama1b_engine.sh`, `../vllm_decode_trace.py` | B200 (vLLM), H100 (vLLM, SGLang) | `round3/engine/` |

Node drivers: `../round3_nvidia_node.sh <tag> <b200|h100>` and `../round3_amd_node.sh <tag>`; the steps run after them on each
node are in `round3/scripts/`.

### Nodes

| tag | instance | driver | stack |
|---|---|---|---|
| `b200r3` | RunPod secure cloud, 1x B200, `vllm/vllm-openai:v0.35.0` container (cgroup: 20.4 CPUs) | 595.112.13 | bench venv: torch 2.15.0+cu132, Triton 3.9.0, flashinfer-python 0.7.7; image: vLLM 0.35.0, torch 2.14.0+cu132 |
| `h100r3` | Lambda on-demand 1x H100 SXM (26 vCPU host, Xeon Platinum 8480+); the same image under Docker with `--cpus 6.8`, the CPU quota of round 2's RunPod H100 | 580.105.08 | same as `b200r3` |
| `mi350x3` | RunPod secure cloud, 1x MI350X (`AMD Instinct MI350 OAM`, 1000 W), `rocm/vllm:latest` of 2026-12-14 | ROCm 10.2 | torch 2.14.0+rocm10.2.0 (HIP 7.17), flash_attn 2.8.3 (Composable Kernel), aiter |

The H100 ran on Lambda to keep the RunPod balance for the B200 and MI350X. RunPod still lists no MI355X, and
Lambda had no B200 capacity. `h100r3b` is a second pass on the
`h100r3` node (item 2).

### Things to know before using the numbers

1. **Chat runs time reasoning tokens.** vLLM 0.35.0's `openai-chat` client starts TTFT at the first chunk with
   content *or* reasoning (`delta.reasoning`), records inter-token gaps on both, and takes the token count from the
   server's `usage.completion_tokens`, which includes reasoning. So TTFT and TPOT cover gpt-oss's whole output.
   "Default sampling" means the client sends no temperature and the server applies the model's generation config.
2. **Random-token prompts and the chat template do not mix with `--ignore-eos`.** gpt-oss ends its reply to a
   random-token prompt after a few hundred tokens; `--ignore-eos` makes the server generate on to the requested
   ~1,050 tokens, and those tokens, after the end of the reply, are never streamed. At temperature 0 the client's
   last chunk arrives about 17% of the way through each request (B200; 1048 tokens per request, median 474 ms to
   the last chunk, about 3 s of wall time per request), so TPOT comes out 6–8× too fast. SUMMARY.md therefore
   gives random 3:1 chat points as output tok/s ÷ C, which uses the server's token count and the run's wall time,
   and prints the stream coverage under each table (about 0.8 at default sampling, about 0.17 at temperature 0).
   Speculative acceptance on those forced tokens says little about a draft model on text; use the ShareGPT tables
   for EAGLE-3 and n-gram (ShareGPT requests end at EOS or 1024 tokens, with no `--ignore-eos`).
3. **B200 order.** To stay within the RunPod balance, the B200 ran its n-gram server last: when the node script
   started it, `round3/scripts/post_b200r3.sh` stopped it (`gptoss/b200r3_chat_ngram_server_stopped.log`), reran
   item 3 (next item), then ran the n-gram points on a new server start (`CHAT_SERVERS=ngram`,
   `gptoss/b200r3_chat_ngram_driver.log`).
4. **B200 item 3 was run twice.** The B200 container had no `Python.h`, so Triton could not build its launcher:
   in the first pass torch.compile (the compiled column) and every Triton GEMV failed, while the eager CUDA-graph
   steps and cuBLAS timings ran normally. After installing `python3.12-dev` the E4 and GEMV processes were rerun
   after the main queue (all fresh processes, as before). The first pass is kept as `*_nohdr.json`/`.log`; its
   eager graph timings match the rerun within 3 µs (fused b1 SDPA, KV 1k: 1452.5–1454.3 vs 1453.1–1454.2 µs;
   KV 4k: 1481.8–1484.0 vs 1483.3–1484.2) and its cuBLAS GEMVs within 0.1 µs. The H100 container got the package before its E4 started. `round3_nvidia_node.sh`
   now installs it.
5. **FlashInfer.** `--attn flashinfer` calls `flashinfer.single_decode_with_kv_cache` (one request, HND layout),
   checked against SDPA before the runs (max error 0.002, `<tag>_flashinfer_test.txt`). Its kernel plus a
   merge-states kernel take more time per step than cuDNN's attention on both chips (`kernsum/`), and the compiled
   step is 140–250 µs slower with it than with SDPA. Why compile loses more than eager was not investigated.
6. **GEMV tuning.** `gemv_splitk.py` sweeps up to 192 Triton configs per shape (split-K 1–8, 4–32 rows per
   program, K tile 256/512, 4/8 warps, 2–4 stages; 168 for K = 2048, where split 8 leaves less than a 512 tile) and checks each one
   against an fp32 reference before timing it. The best config per shape and chip is in `summary.json` and in the JSONs.
7. **MI350X kernels.** A profile of each backend in its own process (`round3/scripts/post_mi350.sh`,
   `mi350x3_kernel_names.txt`) shows `flash_attn` running CK's `ck_tile::FmhaFwdKernel`, `aiter_fa` running aiter's
   assembly `aiter::fmha_fwd_hd128_bf16`, and torch SDPA (non-causal) dispatching to that same aiter kernel. So the
   torch SDPA runs repeat aiter rather than adding a third kernel. In one process only the first
   `torch.profiler` session recorded kernels on this stack, which is why `mi350x3_stack.txt` shows empty lists
   for the second and third backend. Every GEMM and attention phase ran at the 1000 W cap.
8. **vLLM at batch 1 (item 5).** For `unsloth/Llama-3.2-1B-Instruct` (the ungated copy of Llama-3.2-1B-Instruct)
   vLLM 0.35.0 logs "Using Transformers modeling backend", which wraps the model with vLLM's own attention
   (FlashInfer on the B200, FLASH_ATTN on the H100), merged QKV and gate-up linears, torch.compile and CUDA graphs.
   The decode trace runs the engine in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) under nsys, so its
   launch-to-launch time is not the served step time: use its in-graph kernel time and the served TPOT from the
   benchmark. SGLang ran on the H100 only (it was dropped from the B200 for the RunPod balance).
9. **Hosts.** `host` in each JSON is `<redacted>`, `<b200-host-r3>`, `<h100-host-r3>` or `<amd-host-r3>`.
   The nsys reports and SQLite exports are kept outside the repo.
10. **Item 2: the H100's first server compiled kernels while it served.** On `h100r3` per-user speed rose session
   by session (C=64: 39.4, 57.9, 67.2 tok/s; C=128: 41.6, 42.5, 48.5). Polled during the run, the server's
   torch.compile cache directory gained 84, 78, 50, 112, 52, 50, 24, 8, 32, 36 and 16 Triton cubins in the minutes
   17:56 to 18:06 UTC (at least 540), almost all `_topk_forward` and `_sum_bitmatrix_rows`, vLLM's MoE routing
   kernels, compiled in pairs for each new token count. vLLM's log warns about a JIT compile during inference only
   once per kernel name, so the log shows five warnings in the first minute and nothing after. A new server with the
   same settings (`h100r3b`), started at 19:50 after the node's other items, ran 73.0–74.5 / 46.5–48.3 / 36.2–36.9
   tok/s at C = 64 / 128 / 192: sessions within 4% of each other and 2–8% above round 2's main sweep, still below
   round 2's single rechecks (78.9 / 51.7 / 40.1). Round 2 (item 10 of the second follow-up) ruled lazy compilation
   out because the server log's last warning came 9 s into the first slow session. Since the log stops after the
   first compile of each kernel, that argument does not hold, and lazy compiles of these routing kernels are the
   likely cause of round 2's slow main-sweep sessions too (round 2's cache was not inspected). The post-script's
   own cubin counts (`round3/scripts/post_h100r3.sh`) were dropped: it took the first cache directory by name,
   which need not be the base server's.
11. **The H100 container.** Lambda's VM has 26 vCPUs; the vLLM container ran with `--cpus 6.8` to match round 2's
   RunPod H100, whose cgroup allowed 6.8 CPUs. The B200 pod's cgroup allowed 20.4 CPUs. The host CPU models differ
   (the B200's was not recorded), which matters for item 5, where much of each served step is host-side.
12. **Cost.** RunPod: about $14.50 (B200 about 1.3 h, MI350X about 0.4 h). Lambda: H100 SXM about 2.5 h, about
   $12.50. All three instances are terminated.

## Fourth follow-up (round 4), 2026-12-14 (UTC)

Results: [round4/SUMMARY.md](round4/SUMMARY.md) and `round4/summary.json` (rebuild with
`python ../summarize_round4.py`). Logs are committed (`git add -f`).

| what | script | node | files |
|---|---|---|---|
| gpt-oss-20b through the chat endpoint at high load, base vs EAGLE-3, default sampling | `../round4_b200.sh <tag>` (runs `../gptoss_vllm_bench_v2.sh <tag> chat` with its lists set from the environment) | B200 | `round4/gptoss/b200r4_chat_<base\|eagle3>_<in3072_out1024\|sharegpt>_tdef_c<C>_s<K>.json`, `b200r4_chat_*_server.log`, `clocks_b200r4_chat.csv`, `b200r4_cubins_poll.txt`, `round4/b200r4_node.txt`, `round4/b200r4_driver.log` |

### Nodes

| tag | instance | driver | stack |
|---|---|---|---|
| `b200r4` | RunPod secure cloud, 1x B200 (1000 W limit), `vllm/vllm-openai:v0.35.0`; host 2x Xeon 6960P, container cgroup 34.85 CPUs | 595.112.07 | vLLM 0.35.0, torch 2.14.0+cu132 |

### Things to know before using the numbers

1. **Scope.** Of the round-4 brief, only item 1 (B200 EAGLE-3 at high load) ran; the other items were dropped. One
   B200 pod, the same image, servers and client as round 3 item 1, default sampling only: random 3:1 at C = 128,
   192, 256 and then C = 64, ShareGPT at C = 128 and 192, 3 sessions per point, the EAGLE-3 server first. C = 64 ties
   this pod to round 3's: output tok/s 9,277 vs 9,513 (base) and 11,002 vs 10,963 (EAGLE-3). The job started from the
   pod's entrypoint (the two scripts passed in as an environment variable) and results came back through RunPod's
   exec API.
2. **The 100 tok/s point.** Base reaches 100 tok/s per user (output tok/s ÷ C) at C = 128 (99.7); EAGLE-3 crosses it
   between C = 128 (108.2) and C = 192 (77.6), at about 145 users by linear interpolation. Output tok/s there:
   12,743 vs 14,134, **1.11×**. The points that set it (base at C = 128, EAGLE-3 at C = 128 and 192) ran with the GPU
   at its 1000 W limit (985–986 W, SM clock 1.65–1.81 GHz). With each request's mean TTFT taken out of its time the
   crossing points move to about 160 and 163 users and the gain is 1.10×, but that interpolation uses base at C = 192,
   one of the points in the next item, so it is a cross-check only.
3. **Base above 128 users.** On the chat endpoint the base server's output stops growing past C = 128 (12,765, 13,360,
   13,064 tok/s at C = 128, 192, 256) and its median TTFT goes to 3.5 s and 6.5 s. Round 2's base on the same image
   through `/v1/completions` reached 15,195 tok/s at C = 192 with a 173 ms median TTFT, at a slightly lower clock
   (1,705 vs 1,730 MHz); at C = 64 and 128 the two agree within 2% (table in SUMMARY.md). On ShareGPT, base fell from
   21,515 tok/s at C = 128 to 16,130 at C = 192, with the GPU below its power limit at full clock (916 W, 1,965 MHz),
   and the engine's 10 s stats lines show 154–187 requests running, never 192, at 11–18k generated tok/s (18–24k at
   C = 128). So base's ShareGPT C = 192 point was not GPU-bound, and its random 3:1 point at C = 192 delivers 12% less
   than round 2's (13,360 vs 15,195 tok/s) at the same power and a similar clock (round 2 did not run C = 256).
   The cause was not found: the comparison was made after the pod was gone, and the RunPod balance did not cover
   another run. One possibility, untested, is host-side
   work per streamed chunk, which EAGLE-3 roughly halves by returning about 1.9 tokens per request per step. The
   EAGLE-3 server shows no such limit at those points (at its power limit, median TTFT 0.3–1.0 s). So the speed-ups
   at C ≥ 192 (1.11× and 1.19× on random 3:1, 1.64× on ShareGPT) are not EAGLE-3's gain alone. The 1.11× of item 2
   does not use them.
4. **Power limit.** Under load the GPU sat at its 1000 W limit at every point except base random C = 64 (963 W,
   1,957 MHz) and base ShareGPT C = 192. The EAGLE-3 server clocked lower than base at the same C (1,632–1,747 vs
   1,721–1,957 MHz on random 3:1): each of its steps runs the target model on 4 tokens per request to keep about 1.9,
   plus the draft model. Round 2's pod clocked within 25 MHz of this one at C = 128 and 192, so this GPU is not a slow one.
5. **Acceptance did not fall with load.** Mean acceptance length 1.88–1.90 on random 3:1 and 1.95 on ShareGPT at every C
   (round 3, default sampling, C ≤ 64: 1.89–1.96). The random 3:1 figure is mostly over tokens generated past the end
   of gpt-oss's reply (round 3's note 2); stream coverage was 0.82–0.90.
6. **No lazy compiles.** Triton cubins under `~/.triton` and `~/.cache` (vLLM's compile cache) stayed at 121 through the
   EAGLE-3 server's sessions and 167 through the base server's (`b200r4_cubins_poll.txt`, a once-a-minute loop started
   during the first server's start). The per-session counts in `b200r4_chat_cubins.txt` cover `~/.triton/cache` only,
   which vLLM does not use here, so they read 0.
7. **Scheduler.** Both servers ran up to 256 requests at once, peak KV cache use 15–18% of 2.8–3.1M tokens, no
   preemption, `max_num_batched_tokens` 16384 (vLLM's default).
8. **Cost.** RunPod: $6.57 (B200, 44 min at $8.99/h). The pod is terminated.
