# Qwen4 long-context BF16 agreement

Measured on an M1 Max with Vulkan and Linux `7.3.0-ds4-ARCH`. The
[long suite](../README.md#local-qwen4-topic-benchmark) covers 41,600 prompt
tokens and 776 greedy continuation tokens across six cases. Each pass
scores the same BF16 token bytes and all 3,880 top-five alternatives.
The Q4_K model receives the BF16 continuation through the previous token
at every step. The first mismatch ends the exact prefix. Later positions
still count toward top-1 agreement.

Each adaptive pass starts from fresh resident Q4_K weights, with updates
retained across cases. Original uses `429cf69`. Scale search adjusts the
6-bit multipliers after rounding the shared FP16 scales. The larger queue
also lets the three workers fit up to 32 experts per prefill chunk.
Each adaptive configuration ran in forward and reverse order. Both scale search
configurations ran twice in each order to check how worker timing affects results.

## Mean per pass

Hits count top-1 matches out of 776. MAE measures the absolute difference
from BF16 log probabilities, averaged over tokens. Prefix is the mean
number of consecutive greedy matches from the start of each continuation.

| Configuration | Hits | Top-1 | Target MAE | NLL | Top-5 recall | Top-5 MAE | Prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Q4_K | 730.00 | 94.072% | 0.095763 | 0.187972 | 87.242% | 0.598454 | 34.83 |
| Original adaptive | 729.50 | 94.008% | 0.089745 | 0.187561 | 86.585% | 0.592156 | 28.00 |
| Revised scale search | 732.50 | 94.394% | 0.085608 | 0.183957 | 86.972% | 0.590055 | 33.75 |
| Scale search and larger queue | 732.00 | 94.330% | 0.087938 | 0.185222 | 86.688% | 0.581779 | 25.88 |

The revised scale search kept the original three-job queue. Across four
passes it lowered target logprob MAE by 4.61% relative to the original
adaptive fit and by 10.60% relative to static Q4_K. Top-1 agreement rose
by 0.39 percentage points over the original fit. The larger queue
published more updates but discarded about 307 stale jobs per pass,
compared with 31 for the revised search alone.

The gains varied by prompt. The 8K archive contributed most of the MAE
improvement over static Q4_K. The 16K code case gained 1.25 top-1 matches
on average over static Q4_K, while its target MAE rose from 0.03869 to
0.04171. Static Q4_K also retained a small overall advantage in top-five
recall and exact prefix length.

The revised search matched 727 to 737 choices per pass. These repeats
reuse the same six prompts and capture worker timing and order effects.
The small differences in top-1 rates give limited evidence about other
workloads.

## Variation between passes

| Configuration | Order | Hits | Target MAE | NLL |
| --- | --- | ---: | ---: | ---: |
| Original adaptive | Forward | 729 | 0.093623 | 0.189599 |
| Original adaptive | Reverse | 730 | 0.085867 | 0.185522 |
| Revised scale search | Forward | 737 | 0.081991 | 0.177624 |
| Revised scale search | Reverse | 734 | 0.081531 | 0.183108 |
| Revised scale search | Forward repeat | 727 | 0.094835 | 0.190666 |
| Revised scale search | Reverse repeat | 732 | 0.084075 | 0.184432 |
| Scale search and larger queue | Forward | 732 | 0.085132 | 0.179030 |
| Scale search and larger queue | Reverse | 730 | 0.084879 | 0.180158 |
| Scale search and larger queue | Forward repeat | 733 | 0.090358 | 0.189356 |
| Scale search and larger queue | Reverse repeat | 733 | 0.091380 | 0.192343 |

## Per-prompt averages

Revised uses the new scale search with the original queue of three jobs.

| Case | Prompt | Target | Static hits | Original hits | Revised hits | Static MAE | Original MAE | Revised MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| archive-2k | 2,107 | 67 | 65 | 65.00 | 65.00 | 0.05626 | 0.05054 | 0.05305 |
| code-4k | 4,094 | 160 | 158 | 158.50 | 158.00 | 0.02550 | 0.02090 | 0.02465 |
| prose-short | 3,638 | 160 | 148 | 143.00 | 147.75 | 0.10457 | 0.13151 | 0.11644 |
| archive-8k | 8,173 | 69 | 65 | 64.50 | 65.25 | 0.17954 | 0.10773 | 0.09829 |
| prose-long | 7,228 | 160 | 141 | 144.50 | 142.25 | 0.19471 | 0.17672 | 0.16779 |
| code-16k | 16,360 | 160 | 153 | 154.00 | 154.25 | 0.03869 | 0.03850 | 0.04171 |

## Short-prompt control

The [original short suite](results.md) has 16 cases and 1,280 BF16
continuation tokens. The new static TSV matched the saved static TSV byte
for byte. The original adaptive values come from the earlier run. The two
new adaptive passes matched 1,196 and 1,200 choices in forward and reverse
order respectively.

| Configuration | Top-1 | Target MAE | NLL | Top-5 recall | Prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static Q4_K | 92.969% | 0.129243 | 0.260746 | 87.781% | 20.31 |
| Original adaptive | 93.242% | 0.125503 | 0.258004 | 87.680% | 21.44 |
| Revised scale search | 93.594% | 0.121641 | 0.253934 | 87.680% | 23.53 |
