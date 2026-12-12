# Qwen4-35B-A3B

Qwen4-35B-A3B uses the existing Qwen GPU graph with 40 trunk layers, one MTP layer, and eight selected experts out of 256. The BF16 n-gram table occupies 38.15 GiB. By default the engine reads just the requested rows from the GGUF. Add `--ngrams-in-ram` to read the entire table into host memory at startup. Both modes use the same BF16 row decoder.

## Download and run

Choose one of the [two GGUFs on Hugging Face](https://huggingface.co/antirez/qwen4-35b-a3b-gguf).
Each file includes the MTP layer and Qwen's BF16 vision encoder.
The figures in the last column include the encoder.

| File | Download | Weights excluding the n-gram table |
| --- | ---: | ---: |
| `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` | 61.70 GiB | 23.56 GiB |
| `Qwen4-35B-A3B-BF16.gguf` | 105.91 GiB | 67.76 GiB |

For the smaller model with Q4_K routed experts, run

```sh
./download_model.sh qwen4-35b-q4k
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf -p 'Explain why the sky is blue.'
```

On Linux/Apple Silicon the same files run with the Vulkan backend; see the [Vulkan guide](VULKAN_PORT.md) for `make vulkan`.

For the unquantized model with BF16 routed experts, run

```sh
./download_model.sh qwen4-35b-bf16
./ds4 -m gguf/Qwen4-35B-A3B-BF16.gguf -p 'Explain why the sky is blue.'
```

The script verifies the file and points `ds4flash.gguf` at it. If you have
both files, use `-m` as shown above to select one. Add `--mtp` to the
`./ds4` command to enable speculative decoding.

Add context buffers and runtime allocations to the mapped weights when sizing memory. The default disk mode lets the OS cache frequently used n-gram rows. `--ngrams-in-ram` allocates an extra 38.15 GiB and reads it before serving the first prompt.

If you already have a three-part BF16 GGUF with the n-gram table in the last shard, keep the shards together and pass `-m` the `00001-of-00003.gguf` file. The server advertises `qwen4-35b-a3b`, `qwen4-35b-a3b-chat` and `qwen4-35b-a3b-reasoner`.

With both single-file GGUFs you can try [adaptive Q4_K requantization on Vulkan](VULKAN_PORT.md#experimental-qwen4-adaptive-requantization).
Pass the BF16 path to `--qwen-refit` while running the resident Q4_K model.

## Images

Start `./ds4` with either file and type `/read image.png` at the prompt.
You can also use `view_image` in `ds4-agent` or send an image to
[`ds4-server`](SERVER.md#images). On Metal, CUDA, ROCm and Vulkan the encoder
loads at startup, even when streaming experts from the SSD on Metal.
If you supply `--vision FILE`, DwarfStar uses that encoder instead.

The filenames are the same as for the original text-only release.
Rebuild DwarfStar and run your download command again to upgrade.
The script uses Python 3 and curl to check your existing file and fetch
only the extra 861 MiB. It leaves shared files alone, so make a private
copy first if the GGUF itself is a symbolic link or has hard links.
An older build will still see just the text model.

## Sampling

DwarfStar uses the settings from the [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices). You can switch modes without setting the sampler by hand.

| Mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| Non-thinking | 0.7 | 0.8 | 20 | 0 | 1.5 |

The presence penalty subtracts 1.5 from the score of a token once it has appeared in the current reply. It starts fresh for each reply, including the next reply after a tool result. Both modes use a neutral repetition penalty (1.0). Explicit sampling options take precedence. For ordinary greedy decoding in either mode, pass `--temp 0 --presence-penalty 0`.

## Build the weights

Use Qwen's official BF16 safetensors and its `tokenizer-compat` directory. The conversion script uses llama.cpp's layout transforms. The last tensor in the language GGUF is the original n-gram table, aligned to a 16 KiB page. A complete vision GGUF follows it in the same file. Keeping the two tensor directories separate lets `llama-imatrix` load the language model unchanged.

The Q4 packer calibrates the routed gate, up and down projections and copies every other tensor byte for byte from the BF16 conversion. For an expert with no calibration observations, the packer uses the sum of squared weights in each input column. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/a274a3948fa5c917d54a3f28fe8af74bca513688)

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

The Q4 build contains 123 Q4_K tensors across 41 layers. Calibration used 217,088 tokens in 424 windows of 512, including the MTP layer. It recorded activation statistics for 31,458 of the 31,488 expert projections. The other 30 used the weight-energy fallback. All 46,764,858,880 payload bytes in the 789 remaining language tensors were compared with the BF16 GGUF and matched exactly.

The 334 vision tensors are identical in the two files. We compared the image embeddings for seven PNG and JPEG files on an M5 Max, a DGX Spark and a Gorgon Halo with the original Qwen encoder. The lowest cosine similarity for any image token was 0.99991. On each machine, adding the encoder left the measured text log perplexity unchanged for both models on a 256-token sample of C code.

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

### Experimental 2-bit experts

The packer can also apply the DeepSeek V4 Flash Q2 recipe: calibrated IQ2_XXS gate and up projections and Q2_K down projections for every routed expert. Qwen4-35B's expert widths of 2048 and 512 fill whole 256-value blocks, so no row is padded. Every other tensor is copied unchanged, as in the Q4 build.

On a 64 GB machine the BF16 weights do not fit for calibration, so collect the importance matrix from the Q4 GGUF. With Borealis, llama.cpp's automatic load mode skips memory mapping and reads the whole n-gram table into RAM. Pass `-lm mmap`.

```sh
"$LLAMA_BUILD/bin/llama-imatrix" -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf -f calibration.txt -ngl 99 -ot 'per_layer_token_embd.weight=CPU' -lm mmap -c 512 -b 512 -ub 256 --nextn --parse-special --chunks -1 --no-ppl -o importance-q4k.gguf
python gguf-tools/qwen4_35b_quantize.py --input Qwen4-35B-A3B-BF16.gguf --imatrix importance-q4k.gguf --library "$LLAMA_BUILD/bin/libggml-base.so" --source-revision 849378c8db0d4537b7c6731738147378729d8920 --gate-up iq2_xxs --down q2_k --threads 10 --output gguf/Qwen4-35B-A3B-IQ2_XXS-Q2_K-Routed-BF16.gguf
```

The result is 53.06 GiB on disk with 14.06 GiB of resident weights, against 22.71 GiB for Q4. Calibration covered 31,452 of the 31,488 expert projections. The 789 copied language tensors and the vision encoder matched the BF16 GGUF byte for byte.

We scored both quantized files on Vulkan against the fixed local BF16 continuations in `gguf-tools/quality-testing/qwen4-local-bf16`, with no refits. The 16 short prompts cover eight topics. The six long prompts run from 2K to 16K tokens.

| Prompts | File | NLL per token | Top-1 agreement | Top-5 recall | Mean exact prefix |
| --- | --- | ---: | ---: | ---: | ---: |
| Short | Q4_K | 0.2607 | 92.97% | 87.78% | 20.3 |
| Short | 2-bit | 0.7232 | 79.69% | 69.75% | 4.3 |
| Long | Q4_K | 0.1880 | 94.07% | 87.24% | 34.8 |
| Long | 2-bit | 0.4260 | 87.50% | 72.94% | 8.0 |

Sardinian lost the most: top-1 agreement fell from 80.6% to 51.2%. With llama.cpp, perplexity over eight 512-token windows rose from 14.49 to 19.90 on *I promessi sposi* and from 1.515 to 1.586 on `ds4_server.c`. These windows differ from the BF16 table above.

On an M1 Max with Borealis, 2-bit prefill was about 2% faster than Q4 at 2,048 tokens and generation about 9% slower (20.1 against 22.1 tokens/s, battery power-saver profile, alternating runs). A Vulkan profile attributes the gap to the decode kernels. The IQ2_XXS gate/up kernel computes the BF16 shared expert in one slice, and the unpadded Q2_K down projection uses the generic decode kernel.

## Measure throughput

We used the start of *I promessi sposi* as the prompt, from 128 to
16,384 tokens, and asked the Q4 model for another 96 tokens with greedy
decoding. The last two columns show generation after the 8,192-token
prompt. All speeds are in tokens per second.

| Machine | Prefill 128 | Prefill 512 | Prefill 2,048 | Prefill 8,192 | Prefill 16,384 | Generate | With `--mtp` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Max | 915 | 1,647 | 1,906 | 1,832 | 1,780 | 69.2 | 79.3 |
| DGX Spark | 983 | 1,879 | 2,330 | 2,300 | 2,233 | 35.7 | 40.5 |
| Gorgon Halo | 630 | 1,177 | 1,428 | 1,445 | 1,374 | 25.5 | 30.1 |

We kept the model loaded and started a fresh session for each run. The
routed experts were in memory, the n-grams on disk and the OS page cache
warm. We measured prefill with MTP off and the default chunk size. The
table gives the median of three runs at 128 and 512 tokens and two at
each longer length.

You can try the 8,192-token test without MTP like this.

```sh
./ds4-bench -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
    --prompt-file speed-bench/promessi_sposi.txt --ctx-start 8192 --ctx-max 8192 --gen-tokens 96
```

This starts a new process. The first prompt can be slower, especially if
the OS has to read the n-grams from disk. In an earlier test on the Spark,
evicting the n-grams from the page cache took prefill down to 1,122 tokens/s.
An immediate repeat reached 1,624.

### Generation with MTP

The predictor usually scores the first 98,304 vocabulary entries. This
saves reading about 600 MB of weights per guess. If two of the last 32
tokens fall outside that range, it goes back to the full vocabulary.
Chat delimiters don’t count.

The main model checks every proposal against all 248,320 tokens. When
you use temperature sampling it accepts a guess only if it would have
sampled that token. A wrong guess leaves the draw for the next step.

Try this prompt with greedy decoding to see how often the predictor
guesses right.

```sh
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
    --ctx 1024 --nothink --mtp --temp 0 --presence-penalty 0 --mtp-timing -n 96 \
    -p 'In three paragraphs, explain why a B-tree reduces the number of disk reads. Include a numerical example.'
```

Omit both `--mtp` and `--mtp-timing` for the ordinary run. To make the
predictor score the whole vocabulary, set `DS4_QWEN4_MTP_DRAFT_ROWS=0`.
A positive value fixes the number of rows.

We tried 12 prompts with the non-thinking defaults, then repeated four
with top-k disabled. With the same seeds, ordinary decoding and MTP gave
the same 1,248 tokens on each machine. A close call can still go the
other way. On a longer ROCm run a small rounding difference changed which
expert came eighth and eventually changed the next word.
[Speculative generation QA](QWEN4_AGENT_QA.md#optional-speculative-generation)

### Earlier measurements

In an earlier build, the M5 Max reached 1,789 tokens/s at 8,192 tokens
with `--prefill-chunk 4096`. The top token matched the default chunk size
at all 45 positions we tested. Some scores differed slightly on the two
longest prompts. With routed expert streaming also enabled
(`--ssd-streaming --ssd-streaming-cache-experts 4GB`), a 256-token prompt
ran at 510 tokens/s prefill and 39.9 tokens/s decode for 40 generated tokens.

On Spark, CUDA graph replay and ordinary execution agreed on all 48
full-vocabulary predictions in tests with interleaved sessions, batched
decode, session recreation and a forced capture failure. On Gorgon, the
pinned llama.cpp reference ran the same Q4 weights and 8,192-token prose
prompt at 1,073 tokens/s prefill and 26.3 tokens/s decode.

### Hardware comparison

For one ordinary token, the active trunk and output projections account for approximately 5.25 GB of weights. The vocabulary projection accounts for 1.02 GB. The eight experts selected in each layer account for 0.57 GB across the whole trunk. At 8,192 tokens, reading and writing the recurrent state adds about 0.13 GB and reading each needed key and value once adds about 0.17 GB. This gives a working estimate of 5.54 GB per token. On-chip caching can reduce DRAM traffic, while repeated reads, temporary buffers and additional passes can increase it.

| Backend | Peak memory bandwidth | Measured 1 GiB sequential GPU read | Decode estimate at peak bandwidth | Decode estimate at measured read rate |
| --- | ---: | ---: | ---: | ---: |
| M5 Max | 614 GB/s | 556 GB/s | 111 tokens/s | 100 tokens/s |
| DGX Spark | 273 GB/s | 240 GB/s | 49 tokens/s | 43 tokens/s |
| Gorgon Halo | 273 GB/s | 251 GB/s | 49 tokens/s | 45 tokens/s |

The estimates divide bandwidth by the modeled traffic. The sequential read measurements are medians of 12 GPU-timed passes. Access patterns matter. For example, Metal timestamps put the BF16 vocabulary projection at about 1.72 ms, equivalent to roughly 590 GB/s. A short-context Spark trace on the starting build measured 27.38 ms of GPU kernels in a 30.82 ms decode interval. CUDA graph replay now groups each eligible recurrent layer into a single launch. [Apple specifications](https://www.apple.com/macbook-pro/liquid-retina-xdr-display/specs/) · [NVIDIA specifications](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) · [AMD specifications](https://developer.amd.com/playbooks/user-guide/)

Prefill reuses one weight read for many prompt tokens. The trunk projections account for roughly 5.63 billion useful floating-point operations per prompt token before attention score calculation and the recurrent update. A single BF16-weight, FP32-activation projection with 2,048 input channels, 8,192 output channels and 2,048 tokens sustained about 13 TFLOP/s on Metal, 31 on Spark and 7.6 on Gorgon. The full model also runs smaller projections, routes tokens to different experts, reads n-gram rows and updates sequence state. The dense measurement provides a comparison for one part of prefill.
