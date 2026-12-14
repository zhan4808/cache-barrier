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
   **No same-node E4/E5 on the B200.** Those reruns overlapped on the GPU with a second copy of the run
   script (a restart that did not kill the first copy), and the fused-QKV step spread from 2043 to
   2574 µs against 1541 µs in the clean trace on the same node, so they were discarded. The B200
   megakernel table and the B200 trace rows' "untraced step" use the first-round B200 node's E4/E5
   (Lambda, same torch 2.15.0+cu132). Hazy's B200 numbers are clean: three separate sets of three
   runs, including one with nothing else on the GPU, all give 172.0–172.1 ms per 256-token generation.
   Hazy's own `mode=torch` path is eager and CPU-bound and varies by about ±6% between runs.
7. **gpt-oss-20b.** `vllm bench serve`, random data with `--ignore-eos`, input:output 3072:1024 and
   8192:1024, 3x concurrency prompts per point. Per-user speed is 1000 / median TPOT, which leaves out
   time to first token. The GPU throughput at 50 and 100 tok/s per user is linearly interpolated
   between the two concurrency points that bracket it.
8. **Hosts.** Same redaction as above: `host` is `<redacted>`, `<h100-host-c>` or `<b200-host-rp>`; the
   AMD board serial is removed from `attn_mi350x_stack.txt`; the B200 nsys reports are kept outside the repo.

Cost: about $10 on RunPod at list price (B200 43 min at $8.99/h, H100 27 min at $4.39/h, MI350X 16 min
at $5.49/h) and about one H100-hour on Lambda (the attention H100 for 43 min, plus 16 min for an H100 that
never left "booting" and was terminated). Durations are from launch and terminate times; the providers'
billing pages have the exact figures.
