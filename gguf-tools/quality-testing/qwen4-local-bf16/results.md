# Qwen4 Q4_K against local BF16

Measured on an Apple M1 Max using Vulkan, a resident
`Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` and the matching BF16 archive.
The [topic benchmark](../README.md#local-qwen4-topic-benchmark) uses 16 prompts,
two per topic. Both adaptive passes start with the original Q4_K weights.
Background worker timing can change the results.

Across orders, mean continuation loss fell by 1.05%. It fell by 2.93% in
the forward pass and rose by 0.83% in reverse. The average loss improved
on eight of the 16 prompts. The small sample and sensitivity to prompt
order limit what these results show about general model quality.

Each pass scores the same greedy tokens with the BF16 prefix supplied at each step.

| Order | Updates | Distinct experts | Repeats | Changed blocks | Stale | Unchanged | Mean reduction | Pooled reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forward | 1954 | 926 | 1028 | 17821984 | 10 | 0 | 5.456% | 7.791% |
| reverse | 1950 | 937 | 1013 | 17856637 | 15 | 0 | 5.480% | 7.799% |

Each update changes at least one Q4_K block in a layer’s routed expert. Mean reduction weights updates equally. Pooled reduction weights them by the activation-weighted squared error before the fit.

First updates and repeats are counted separately within each pass.

| Update type | Updates | Mean reduction | Pooled reduction |
| --- | ---: | ---: | ---: |
| First | 1863 | 6.923% | 10.343% |
| Repeat | 2041 | 4.139% | 5.267% |
| All | 3904 | 5.468% | 7.795% |

| Pass | Tokens | NLL per token | Target logprob MAE | Top-1 matches | Top-1 rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 1280 | 0.260746 | 0.129243 | 1190 | 92.969% |
| forward | 1280 | 0.253094 | 0.122365 | 1192 | 93.125% |
| reverse | 1280 | 0.262913 | 0.128641 | 1195 | 93.359% |

Updates are counted when applied. Work can carry over from earlier prompts in the same pass. Topic reductions combine both orders. Positive NLL reduction means the adaptive model assigned the reference tokens higher probability on average.

| Topic | Forward | Reverse | Updates | Mean error reduction | Pooled reduction | Static NLL | Adaptive NLL | NLL reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Biology | 242 | 243 | 485 | 4.620% | 5.459% | 0.251115 | 0.235854 | +6.078% |
| Chemistry | 245 | 245 | 490 | 5.069% | 6.153% | 0.175374 | 0.176153 | -0.444% |
| Physics | 245 | 245 | 490 | 4.932% | 6.119% | 0.135025 | 0.131723 | +2.445% |
| Electronics | 245 | 244 | 489 | 6.064% | 8.997% | 0.179635 | 0.160796 | +10.487% |
| Sardinian | 244 | 242 | 486 | 6.980% | 10.659% | 0.716212 | 0.724407 | -1.144% |
| Astronomy | 245 | 243 | 488 | 5.096% | 5.902% | 0.163036 | 0.156852 | +3.793% |
| Music | 243 | 246 | 489 | 5.820% | 10.599% | 0.180657 | 0.175458 | +2.878% |
| Geology | 245 | 242 | 487 | 5.162% | 6.016% | 0.284917 | 0.302787 | -6.272% |
| All | 1954 | 1950 | 3904 | 5.468% | 7.795% | 0.260746 | 0.258004 | +1.052% |
