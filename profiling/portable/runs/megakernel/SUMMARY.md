### b200

Versions: hazy 7309cec mpk 12b0502c Build cuda_12.8.r12.8/compiler.35583870_0 torch-cu128 2.11.0+cu128

Llama-3.2-1B, batch 1, BF16. Hazy steps average over a context that grows from the ~40-token prompt to ~300 tokens; E4 uses a fixed 1k-token KV cache. Hazy also computes the LM head (+501 MiB per step) and E4 does not, so compare effective TB/s, not step time.

| approach | step µs (mean of runs) | tokens/s | MiB read per step | effective TB/s | runs |
|---|---|---|---|---|---|
| Hazy megakernel (mode=mk), with LM head | 675 | 1482 | 2363 | 3.67 | 3 |
| decode_floor_bench E4, torch.compile + CUDA graph, fused QKV, no LM head [first-round node] | 780 | 1282 | 1888 | 2.54 | 5 |
| decode_floor_bench E4, CUDA graph, fused QKV, no LM head [first-round node] | 1591 | 628 | 1888 | 1.24 | 5 |
| decode_floor_bench E4, CUDA graph, unfused, no LM head [first-round node] | 1648 | 607 | 1888 | 1.20 | 5 |
| Hazy repo's PyTorch path (mode=torch, eager), with LM head | 5887 | 170 | 2363 | 0.42 | 3 |

E5 PDL (first-round node): 1.176 µs per kernel without PDL, 0.957 µs with (19% hidden), 5 processes.

### h100sxm

Versions: hazy 7309cec mpk 12b0502c Build cuda_12.8.r12.8/compiler.35583870_0 torch-cu128 2.11.0+cu128

Llama-3.2-1B, batch 1, BF16. Hazy steps average over a context that grows from the ~40-token prompt to ~300 tokens; E4 uses a fixed 1k-token KV cache. Hazy also computes the LM head (+501 MiB per step) and E4 does not, so compare effective TB/s, not step time.

| approach | step µs (mean of runs) | tokens/s | MiB read per step | effective TB/s | runs |
|---|---|---|---|---|---|
| Hazy megakernel (mode=mk), with LM head | 1006 | 994 | 2363 | 2.46 | 3 |
| decode_floor_bench E4, torch.compile + CUDA graph, fused QKV, no LM head | 1018 | 982 | 1888 | 1.94 | 3 |
| decode_floor_bench E4, CUDA graph, fused QKV, no LM head | 1860 | 538 | 1888 | 1.06 | 3 |
| decode_floor_bench E4, CUDA graph, unfused, no LM head | 1922 | 520 | 1888 | 1.03 | 3 |
| Hazy repo's PyTorch path (mode=torch, eager), with LM head | 6345 | 158 | 2363 | 0.39 | 3 |

E5 PDL (this node): 0.997 µs per kernel without PDL, 0.632 µs with (37% hidden), 3 processes.

MPK (Mirage persistent kernel), Qwen3-0.6B:

- demo_mk: failed: `Error encountered during transpiling. The number of arguments does not match the number of markers in the template string.fmt_str: kernel::multitoken_paged_atte`
- hopper_mk: failed: `AttributeError: module 'mirage' has no attribute 'speculative'`
- demo_torch: per-token latency 13.112 ms over 3 runs (the demo divides by prompt + generated tokens; see README)
- batchperf: failed: `Error encountered during transpiling. The number of arguments does not match the number of markers in the template string.fmt_str: kernel::multitoken_paged_atte`

