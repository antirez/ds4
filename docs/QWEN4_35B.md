# Qwen4-35B-A3B

Qwen4-35B-A3B uses the existing Qwen GPU graph with 40 trunk layers, one MTP layer, and eight selected experts out of 256. The BF16 n-gram table occupies 38.15 GiB. By default the engine reads just the requested rows from the GGUF. Add `--ngrams-in-ram` to read the entire table into host memory at startup. Both modes use the same BF16 row decoder.

```sh
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf -p 'Explain why the sky is blue.'
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --ngrams-in-ram
```

The original BF16 and routed Q4 builds use the same executable. The native loader also accepts a three-part BF16 GGUF with the n-gram table in the last shard. Keep the shards together and pass `-m` the `00001-of-00003.gguf` file. The server advertises `qwen4-35b-a3b`, `qwen4-35b-a3b-chat` and `qwen4-35b-a3b-reasoner`.

| File | Total | Weights ahead of the n-gram table |
| --- | ---: | ---: |
| `Qwen4-35B-A3B-BF16.gguf` | 105.07 GiB | 66.92 GiB |
| `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` | 60.86 GiB | 22.71 GiB |

Add context buffers and runtime allocations to the mapped weights when sizing memory. The default disk mode lets the OS cache frequently used n-gram rows. `--ngrams-in-ram` allocates an extra 38.15 GiB and reads it before serving the first prompt.

## Sampling

DwarfStar uses the settings from the [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices). You can switch modes without setting the sampler by hand.

| Mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| Non-thinking | 0.7 | 0.8 | 20 | 0 | 1.5 |

The presence penalty subtracts 1.5 from the score of a token once it has appeared in the current reply. It starts fresh for each reply, including the next reply after a tool result. Both modes use a neutral repetition penalty (1.0). Explicit sampling options take precedence. For ordinary greedy decoding in either mode, pass `--temp 0 --presence-penalty 0`.

## Build the weights

Use Qwen's official BF16 safetensors and its `tokenizer-compat` directory. The conversion script uses llama.cpp's layout transforms and writes the original n-gram table last, aligned to a 16 KiB page. The Q4 packer calibrates the routed gate, up and down projections and copies every other tensor byte for byte from the BF16 conversion. For an expert with no calibration observations, the packer uses the sum of squared weights in each input column. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/a274a3948fa5c917d54a3f28fe8af74bca513688)

From the DwarfStar checkout, with the llama.cpp converter dependencies installed and `LLAMA_CPP` and `LLAMA_BUILD` pointing to its source and build directories, respectively, run the following commands. The importance collector runs the trunk and speculative layer on the GPU and keeps the n-gram table on the CPU.

```sh
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir Qwen4-35B-A3B
python gguf-tools/qwen4_35b_bf16.py --checkpoint Qwen4-35B-A3B --llama-cpp "$LLAMA_CPP" --output Qwen4-35B-A3B-BF16.gguf
python gguf-tools/imatrix/render_qwen4_35b.py --checkpoint Qwen4-35B-A3B > calibration.txt
"$LLAMA_BUILD/bin/llama-imatrix" -m Qwen4-35B-A3B-BF16.gguf -f calibration.txt -ngl 99 -ot 'per_layer_token_embd.weight=CPU' -c 512 -b 512 -ub 256 --nextn --parse-special --chunks -1 --no-ppl -o importance.gguf
python gguf-tools/qwen4_35b_quantize.py --input Qwen4-35B-A3B-BF16.gguf --imatrix importance.gguf --library "$LLAMA_BUILD/bin/libggml-base.so" --source-revision 849378c8db0d4537b7c6731738147378729d8920 --down q4_k --threads 16 --output gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

On macOS, point `--library` at `libggml-base.dylib`. `--down mxfp4` selects the optional MXFP4 down-projection format.

## Quantization and validation

The Q4 build contains 123 Q4_K tensors across 41 layers. Calibration used 217,088 tokens in 424 windows of 512, including the MTP layer. It recorded activation statistics for 31,458 of the 31,488 expert projections. The other 30 used the weight-energy fallback. All 46,764,858,880 payload bytes in the 789 remaining tensors were compared with the BF16 GGUF and matched exactly.

For the down projection, Q4_K gave 7.1–7.4% relative L2 weight error on 12 original BF16 experts from three layers. MXFP4 gave 11.6–11.9% on the same weights. In the final GGUF, the median relative L2 errors on 492 sampled rows per projection were 7.37% for gate, 7.34% for up and 7.32% for down.

The vocabulary in both GGUFs matched Qwen's tokenizer for all 248,320 decoded IDs, 1,495 encoded strings and 32 rendered chat histories. Cases included reasoning, tools and role-marker strings inside message content.

Held-out perplexity was measured with the same llama.cpp build on both GGUFs, using eight 512-token windows from each corpus. Lower is better. These are small samples.

| Corpus | BF16 | Routed Q4_K |
| --- | ---: | ---: |
| Italian prose from *I promessi sposi* | 22.0588 | 21.6487 |
| C source from `ds4_server.c` | 1.5604 | 1.5767 |

Nine teacher-forced cases covered arithmetic, code, Italian, Chinese, reasoning and identifier retrieval in prompts of 276, 4,736 and 15,136 tokens. With the same implementation of llama.cpp, Q4_K and BF16 chose the same top token at 42 of 45 positions. The mean KL divergence from BF16 to Q4_K was 0.0794 nats. The native tests also compared all 248,320 logits at each position, including predictions where the two models selected different tokens.

On each of Metal, CUDA and ROCm, BF16 and Q4_K both retrieved the entire six-token identifier at all three lengths. Each native backend agreed with llama.cpp on 42 of 45 top choices in BF16 and 43 of 45 in Q4_K. Switching the Q4_K n-grams between disk and RAM produced bit-identical logits across every tested position on each backend.

We also tested the coding agent on four successive requests in the same repository, with independent checks after every reply. [Coding-agent QA results](QWEN4_AGENT_QA.md)

## Measure throughput

The benchmark takes the first 8,192 tokens of Italian prose and generates 96 ordinary greedy tokens.

```sh
./ds4-bench -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
    --prompt-file speed-bench/promessi_sposi.txt --ctx-start 8192 --ctx-max 8192 --gen-tokens 96
```

The table gives tokens per second with the default prefill chunk, resident routed experts, disk-backed n-grams and a warm OS page cache. Each run starts a fresh process. Model loading is outside the timed interval. At 2,048 and 8,192 tokens we ran the old, new, new and old builds in that order and report the mean for each build.

| Backend | Prefill 128 | Prefill 512 | Prefill 2,048 | Prefill 8,192 | Prefill 16,384 | Decode after 8,192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Max, 40-core GPU, Metal | 961 | 1,500 | 1,758 | 1,586 | 1,614 | 70.0 |
| DGX Spark, GB10, CUDA | 347 | 934 | 1,519 | 1,758 | 1,752 | 33.9 |
| Gorgon Halo, Radeon 8065S, ROCm | 292 | 619 | 802 | 848 | 837 | 21.6 |

In the same 8,192-token runs, the starting build `3adc0b56` gave 1,381 prefill and 59.8 decode on M5 Max, 1,631 and 31.9 on Spark, and 651 and 20.9 on Gorgon. On each backend, all 45 full-vocabulary logit vectors matched the starting build byte for byte with both the routed Q4 and original BF16 models. Switching Q4 n-grams from disk to RAM also preserved every tested logit. On Spark we also compared CUDA graph replay with ordinary execution across interleaved sessions, batched decode, session recreation and a forced capture failure. All 48 full-vocabulary predictions in each comparison matched.

On the M5 Max, `--prefill-chunk 4096` reached 1,789 tokens/s at 8,192 tokens with disk-backed Q4 n-grams. Earlier paired tests also found an improvement for BF16. Both chunk sizes kept all 45 tested top-token choices, with small differences in individual scores on the longest two prompts. With routed expert streaming also enabled (`--ssd-streaming --ssd-streaming-cache-experts 4GB`), a separate 256-token prompt ran at 510 tokens/s prefill and 39.9 tokens/s decode for 40 generated tokens.

Prompt reuse affects the disk results. On the starting Spark build, advising Linux to evict the n-gram region before an 8,192-token run gave 1,122 tokens/s. An immediate repeat reached 1,624. On Gorgon, the pinned llama.cpp reference ran the same Q4 weights and prompt at 1,073 tokens/s prefill and 26.3 tokens/s decode.

With `--mtp`, the small predictor can save a read of about 600 MB per draft. It normally scores the first 98,304 vocabulary entries. If two of the last 32 tokens are outside this range, it goes back to the full vocabulary. Chat delimiters don’t count. This helps on code and lets the predictor keep up when the reply switches languages. The main model always checks every proposal against all 248,320 tokens. Temperature sampling uses the target distribution automatically.

Use `DS4_QWEN4_MTP_DRAFT_ROWS=0` for the full draft head, or give it a fixed number of rows. The comparison below used 65,536.

```sh
DS4_QWEN4_MTP_DRAFT_ROWS=65536 ./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
    --ctx 1024 --nothink --mtp --temp 0 --presence-penalty 0 --mtp-timing -n 96 \
    -p 'In three paragraphs, explain why a B-tree reduces the number of disk reads. Include a numerical example.'
```

Two greedy prompts were capped at 96 new tokens. The 65,536-row draft reproduced the ordinary output byte for byte on both prompts and all three devices. A longer ROCm prose test found a different greedy word when a near tie changed the eighth expert selected by the target model. [Speculative generation QA](QWEN4_AGENT_QA.md#optional-speculative-generation)

| Backend | B-tree, ordinary | B-tree, MTP | Count, ordinary | Count, MTP |
| --- | ---: | ---: | ---: | ---: |
| M5 Max | 74.0 | 96.4 | 73.9 | 135.7 |
| DGX Spark | 35.4 | 44.6 | 36.7 | 66.2 |
| Gorgon Halo | 21.9 | 17.1 | 22.2 | 22.1 |

### Hardware comparison

For one ordinary token, the active trunk and output projections account for approximately 5.25 GB of weights. The vocabulary projection accounts for 1.02 GB. The eight experts selected in each layer account for 0.57 GB across the whole trunk. At 8,192 tokens, reading and writing the recurrent state adds about 0.13 GB and reading each needed key and value once adds about 0.17 GB. This gives a working estimate of 5.54 GB per token. On-chip caching can reduce DRAM traffic, while repeated reads, temporary buffers and additional passes can increase it.

| Backend | Peak memory bandwidth | Measured 1 GiB sequential GPU read | Decode estimate at peak bandwidth | Decode estimate at measured read rate |
| --- | ---: | ---: | ---: | ---: |
| M5 Max | 614 GB/s | 556 GB/s | 111 tokens/s | 100 tokens/s |
| DGX Spark | 273 GB/s | 240 GB/s | 49 tokens/s | 43 tokens/s |
| Gorgon Halo | 273 GB/s | 251 GB/s | 49 tokens/s | 45 tokens/s |

The estimates divide bandwidth by the modeled traffic. The sequential read measurements are medians of 12 GPU-timed passes. Access patterns matter. For example, Metal timestamps put the BF16 vocabulary projection at about 1.72 ms, equivalent to roughly 590 GB/s. A short-context Spark trace on the starting build measured 27.38 ms of GPU kernels in a 30.82 ms decode interval. CUDA graph replay now groups each eligible recurrent layer into a single launch. [Apple specifications](https://www.apple.com/macbook-pro/liquid-retina-xdr-display/specs/) · [NVIDIA specifications](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) · [AMD specifications](https://developer.amd.com/playbooks/user-guide/)

Prefill reuses one weight read for many prompt tokens. The trunk projections account for roughly 5.63 billion useful floating-point operations per prompt token before attention score calculation and the recurrent update. A single BF16-weight, FP32-activation projection with 2,048 input channels, 8,192 output channels and 2,048 tokens sustained about 13 TFLOP/s on Metal, 31 on Spark and 7.6 on Gorgon. The full model also runs smaller projections, routes tokens to different experts, reads n-gram rows and updates sequence state. The dense measurement provides a comparison for one part of prefill.
