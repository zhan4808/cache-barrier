# Round 4: B200 EAGLE-3 at high load

One RunPod B200 (secure cloud), `vllm/vllm-openai:v0.35.0`, gpt-oss-20b through `/v1/chat/completions` (`gptoss_vllm_bench_v2.sh <tag> chat`, as round 3 item 1), driven by `round4_b200.sh`. Base server and EAGLE-3 server (`RedHatAI/gpt-oss-20b-speculator.eagle3`, 3 speculative tokens), prefix caching off, the server's default sampling (no `--temperature`). Random 3:1 = 3072 in / 1024 out ±50% with `--ignore-eos`; ShareGPT = real conversations, requests end at EOS or 1024 tokens. 3 sessions per point, 4×C prompts per session (`--seed 10C+K`), after a 256-prompt warmup at C=256 on each server. EAGLE-3 server ran first.

Per-user speed: random 3:1 = output tok/s ÷ C (the server's token count over the run's wall time; the client's TPOT is not valid there, see round 3's SUMMARY item 1); ShareGPT = 1000 / median TPOT, with output tok/s ÷ C beside it. Acceptance length counts the target token (1.0 = no draft accepted); on random 3:1 most tokens are generated past the end of gpt-oss's reply, so its acceptance says little about real text. Mean [min–max] over the 3 sessions; speed-up = EAGLE-3 ÷ base output tok/s at the same C.

**Read before using the C ≥ 192 speed-ups:** above C = 128 the base server falls behind round 2's base on `/v1/completions` (table below) and on ShareGPT at C = 192 it was not GPU-bound, cause not found; see runs/README.md, round 4, notes 2–3. The 100 tok/s comparison uses base at C = 128.

Node: image: vllm/vllm-openai:v0.35.0; NVIDIA B200, 595.112.07, 1965 MHz, 1000.00 W; Model name: Intel(R) Xeon(R) 6960P; Thread(s) per core: 2; Core(s) per socket: 72; Socket(s): 2; NUMA node(s): 6; nproc 288 cgroup cpu.max 3485000 100000

## Random 3:1 (±50%), default sampling

| C | server | sessions | output tok/s | total tok/s | per-user tok/s | per-user excl. TTFT | accept len | median TTFT ms | GPU W / SM MHz | EAGLE-3 speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | base | 3 | 9,277 [9,227–9,307] | 38,008 [37,649–38,676] | 145.0 [144.2–145.4] | 155.1 [154.4–156.0] | – | 103 [102–103] | 963 / 1,957 |  |
| 64 | eagle3 | 3 | 11,002 [10,803–11,261] | 45,071 [44,316–45,616] | 171.9 [168.8–176.0] | 184.9 [181.5–189.9] | 1.89 [1.88–1.92] | 107 [103–111] | 984 / 1,747 | 1.19× |
| 128 | base | 3 | 12,765 [12,613–12,921] | 51,655 [51,447–51,836] | 99.7 [98.5–100.9] | 107.9 [106.4–109.2] | – | 184 [175–192] | 985 / 1,807 |  |
| 128 | eagle3 | 3 | 13,856 [13,679–14,029] | 56,069 [55,859–56,218] | 108.2 [106.9–109.6] | 117.5 [116.2–119.0] | 1.90 [1.89–1.92] | 178 [171–193] | 985 / 1,671 | 1.09× |
| 192 | base | 3 | 13,360 [13,231–13,487] | 54,203 [53,845–54,622] | 69.6 [68.9–70.2] | 92.0 [90.9–93.2] | – | 3,522 [3,410–3,615] | 986 / 1,730 |  |
| 192 | eagle3 | 3 | 14,891 [14,828–14,971] | 60,413 [60,262–60,634] | 77.6 [77.2–78.0] | 85.2 [84.6–86.2] | 1.88 [1.88–1.89] | 327 [303–354] | 986 / 1,652 | 1.11× |
| 256 | base | 3 | 13,064 [12,877–13,239] | 53,200 [52,275–53,727] | 51.0 [50.3–51.7] | 75.4 [72.1–79.9] | – | 6,524 [5,992–7,362] | 985 / 1,721 |  |
| 256 | eagle3 | 3 | 15,529 [15,065–15,803] | 63,229 [61,747–64,153] | 60.7 [58.8–61.7] | 68.6 [66.7–69.7] | 1.89 [1.88–1.90] | 966 [727–1,244] | 986 / 1,632 | 1.19× |

Stream coverage (last visible chunk ÷ request wall time; round 3 found ~0.8 at default sampling): base C=64: 0.83 [0.82–0.84]; eagle3 C=64: 0.82 [0.80–0.83]; base C=128: 0.83 [0.82–0.85]; eagle3 C=128: 0.82 [0.79–0.83]; base C=192: 0.90 [0.88–0.91]; eagle3 C=192: 0.82 [0.80–0.85]; base C=256: 0.88 [0.88–0.89]; eagle3 C=256: 0.86 [0.84–0.86].

Tokens per request (in / out): base C=64: 3,174 / 1,024; eagle3 C=64: 3,174 / 1,024; base C=128: 3,132 / 1,028; eagle3 C=128: 3,132 / 1,028; base C=192: 3,135 / 1,026; eagle3 C=192: 3,135 / 1,026; base C=256: 3,128 / 1,018; eagle3 C=256: 3,128 / 1,018.

## ShareGPT, default sampling

| C | server | sessions | output tok/s | total tok/s | per-user tok/s | per-user excl. TTFT | TPOT per-user | accept len | median TTFT ms | GPU W / SM MHz | EAGLE-3 speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | base | 3 | 21,515 [21,400–21,690] | 28,462 [28,280–28,673] | 168.1 [167.2–169.4] | 177.9 [176.4–179.5] | 196.5 [196.4–196.6] | – | 209 [185–241] | 983 / 1,914 |  |
| 128 | eagle3 | 3 | 24,114 [23,464–24,489] | 31,977 [31,017–32,466] | 188.4 [183.3–191.3] | 199.1 [196.9–200.5] | 223.3 [221.7–224.1] | 1.95 [1.93–1.97] | 118 [84–182] | 979 / 1,728 | 1.12× (TPOT 1.14×) |
| 192 | base | 3 | 16,130 [15,654–16,652] | 21,575 [20,874–22,117] | 84.0 [81.5–86.7] | 97.8 [96.1–100.3] | 89.9 [87.4–92.4] | – | 1,016 [950–1,076] | 916 / 1,965 |  |
| 192 | eagle3 | 3 | 26,378 [26,235–26,513] | 35,220 [34,965–35,714] | 137.4 [136.6–138.1] | 156.5 [155.8–157.2] | 162.4 [161.0–163.2] | 1.95 [1.94–1.96] | 784 [772–796] | 983 / 1,717 | 1.64× (TPOT 1.81×) |

Tokens per request (in / out): base C=128: 291 / 902; eagle3 C=128: 291 / 893; base C=192: 304 / 900; eagle3 C=192: 304 / 907.

## Round 3's B200 points (another pod) beside this node's

Round 3's default-sampling chat points on the B200 at C ≤ 64. Where this node ran the same point (random 3:1 at C=64) the two are side by side; the rest are round 3's alone, for the curve below.

| data | C | server | round 3 output tok/s | round 3 per-user | round 3 accept | round 4 output tok/s | round 4 per-user | round 4 accept |
|---|---|---|---|---|---|---|---|---|
| random 3:1 | 8 | base | 2,528 [2,493–2,596] | 316.0 [311.6–324.5] | – | – | – | – |
| random 3:1 | 8 | eagle3 | 3,317 [3,161–3,428] | 414.7 [395.1–428.6] | 1.95 [1.88–2.00] | – | – | – |
| random 3:1 | 32 | base | 6,464 [6,389–6,552] | 202.0 [199.6–204.7] | – | – | – | – |
| random 3:1 | 32 | eagle3 | 7,803 [7,609–8,007] | 243.8 [237.8–250.2] | 1.90 [1.85–1.98] | – | – | – |
| random 3:1 | 64 | base | 9,513 [9,451–9,599] | 148.6 [147.7–150.0] | – | 9,277 [9,227–9,307] | 145.0 [144.2–145.4] | – |
| random 3:1 | 64 | eagle3 | 10,963 [10,747–11,372] | 171.3 [167.9–177.7] | 1.89 [1.88–1.90] | 11,002 [10,803–11,261] | 171.9 [168.8–176.0] | 1.89 [1.88–1.92] |
| ShareGPT | 1 | base | 539 [537–540] | 551.5 [550.7–552.7] | – | – | – | – |
| ShareGPT | 1 | eagle3 | 700 [682–725] | 711.8 [689.1–739.4] | 1.96 [1.91–2.03] | – | – | – |
| ShareGPT | 8 | base | 2,713 [2,597–2,777] | 368.0 [367.5–368.8] | – | – | – | – |
| ShareGPT | 8 | eagle3 | 3,597 [3,571–3,639] | 508.6 [504.9–514.7] | 1.96 [1.92–2.02] | – | – | – |
| ShareGPT | 32 | base | 7,587 [7,473–7,741] | 273.3 [271.7–276.2] | – | – | – | – |
| ShareGPT | 32 | eagle3 | 10,300 [10,019–10,482] | 375.7 [374.4–377.0] | 1.96 [1.95–1.96] | – | – | – |
| ShareGPT | 64 | base | 13,154 [12,962–13,339] | 237.5 [236.5–238.1] | – | – | – | – |
| ShareGPT | 64 | eagle3 | 16,964 [16,906–17,012] | 318.5 [316.0–320.6] | 1.94 [1.93–1.94] | – | – | – |

## Throughput at 100 tok/s per user (random 3:1)

Linear interpolation between the two concurrency points whose per-user speed brackets 100, from this node's points (C = 64–256). Two measures: output tok/s ÷ C (each request's tokens over its whole wall time, waiting for the first token included) and the same with the mean TTFT taken out.

| per-user measure | server | bracketing C | users | output tok/s | total tok/s |
|---|---|---|---|---|---|
| output tok/s ÷ C | base | [64, 128] | 128 | 12,743 | 51,572 |
| output tok/s ÷ C | eagle3 | [128, 192] | 145 | 14,134 | 57,236 |
| excl. TTFT | base | [128, 192] | 160 | 13,059 | 52,916 |
| excl. TTFT | eagle3 | [128, 192] | 163 | 14,418 | 58,427 |

EAGLE-3 gain at 100 tok/s per user (output tok/s ÷ C): **1.11×** output tok/s (145 vs 128 users).  
EAGLE-3 gain at 100 tok/s per user (excl. TTFT): **1.10×** output tok/s (163 vs 160 users).  

## Base server: chat endpoint (this round) vs completions endpoint (round 2)

Round 2's B200 (`b200rp2`, another RunPod pod, same image and 1000 W limit) ran the same random 3:1 points through `/v1/completions` with raw prompts, 3 sessions each. GPU power and SM clock are medians over each session.

| C | round 2 output tok/s | round 2 median TTFT ms | round 2 W / MHz | round 4 output tok/s | round 4 median TTFT ms | round 4 W / MHz |
|---|---|---|---|---|---|---|
| 64 | 9,203 [9,131–9,299] | 107 [101–112] | 966 / 1,960 | 9,277 [9,227–9,307] | 103 [102–103] | 963 / 1,957 |
| 128 | 12,952 [12,770–13,097] | 131 [127–135] | 985 / 1,827 | 12,765 [12,613–12,921] | 184 [175–192] | 985 / 1,807 |
| 192 | 15,195 [15,139–15,282] | 173 [166–187] | 987 / 1,705 | 13,360 [13,231–13,487] | 3,522 [3,410–3,615] | 986 / 1,730 |


## Checks

Triton cache cubins after each session: eagle3: 0 after the first, 0 after the last (18 sessions); base: 0 after the first, 0 after the last (18 sessions).
Cubins under ~/.triton and ~/.cache (polled each minute), eagle3 server: 121 at the first poll inside its sessions, 121 at the last (15 polls); 121 at the last poll before them.
Cubins under ~/.triton and ~/.cache (polled each minute), base server: 167 at the first poll inside its sessions, 167 at the last (18 polls); 167 at the last poll before them.
eagle3 server: max requests running at once 256, max waiting 168, peak KV cache use 18.4% of 2,805,911 tokens, max_num_batched_tokens 16384, preemption mentions 0.
base server: max requests running at once 256, max waiting 130, peak KV cache use 15.4% of 3,127,842 tokens, max_num_batched_tokens 16384, preemption mentions 0.
Under load (power > 300 W, 1643 samples): SM clock median 1725 MHz, power median 984 W, max 1005 W.
