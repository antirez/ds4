# Models and Vision

[README](../README.md) | [Getting started](../README.md#start-here)

DwarfStar is not a general GGUF runner. Use the download targets below: other
GGUFs may have unsupported tensor layouts, metadata, or quantization mixes.
Run `./download_model.sh --help` for filenames and all available targets.

Main-model downloads update `ds4flash.gguf`. Encoders, draft models, packaged
FP8 weights, and split PRO pieces do not. Pass `-m FILE` to avoid depending on
which model was downloaded last.

Some downloads require the Hugging Face CLI; the script prints installation
instructions when needed. Authentication is optional for public weights;
your cached Hugging Face token or `HF_TOKEN` is used when present.

## DeepSeek V4

| Target | Use |
| --- | --- |
| `ds4f-q2` | Flash 0731, about 81 GiB; starting point for 96/128 GB systems |
| `ds4f-q2-q4` | Mostly Q2, with the last six routed-expert layers at Q4; needs more memory |
| `ds4f-q4` | Flash 0731 Q4; larger-memory or distributed systems |
| `ds4f-mxfp4` | Native MXFP4 routed experts; larger-memory or distributed systems |
| `pro-q2-imatrix` | PRO 0813; 512 GB resident target, or SSD streaming |
| `pro-q4-split` | Both PRO Q4 pieces for pipeline execution |

```sh
./download_model.sh ds4f-q2
./ds4
```

The Flash Q2 recipe spends most of its compression on routed experts:
IQ2_XXS gate/up and Q2_K down. Other components use higher precision, including
Q8 projections, shared experts and output, plus F16/F32 tensors. They are not
all untouched source weights. The imatrix guides the routed quantization.

The MXFP4 recipe preserves DeepSeek's released MXFP4 routed experts without
requantizing them. Metal and CUDA support it. Blackwell uses native FP4 matrix
instructions and FP4 activations for batched expert work; CUDA decode and
other CUDA architectures use Q8 activations. ROCm also has a resident MXFP4
path, including pipeline execution for models too large for one host.

To build weights rather than download them, see [GGUF tools](../gguf-tools/README.md).

## DeepSeek V4.1 Flash

V4.1 Flash text and vision inference work on Metal. CUDA supports text with
Q2 SSD streaming on one Spark or resident shards across two Sparks. ROCm
supports single-host text inference with SSD streaming. It needs its own
GGUF, tokenizer and inference graph; V4 Flash weights and DSpark support files
are not interchangeable with it.

| Target | File size | Main weights |
| --- | ---: | ---: |
| `ds41f-q2` | 341 GiB | 152 GiB |
| `ds41f-q4` | 483 GiB | 294 GiB |
| `ds41f-mxfp4` | 467 GiB | 278 GiB |

Q2 and Q4 use imatrix-calibrated routed experts; MXFP4 uses OCP MXFP4 routed
experts with higher-precision attention, shared experts and output weights.
All include 189 GiB of Engram tables. Engram rows are read directly from the
file as needed in every mode, never loaded as a resident table. Keep the GGUF
on a fast local SSD.

On one 128 GB Mac, use SSD streaming. Leave the expert cache budget automatic:

```sh
./download_model.sh ds41f-q2
./ds4 -m gguf/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --ctx 32768
```

Use `ds4-agent` or `ds4-server` with the same model and memory options.
On a DGX Spark, add `--cuda`; see the [Spark guide](DGX_SPARK.md#deepseek-v41-flash).
`--think-level 25` sets reasoning effort explicitly; the range is 1 to 100,
with 0 disabling thinking. `/think 25` changes it in the CLI or native agent.
`--think` selects 75 and `--think-max` selects 100.

For two 128 GB Macs or Sparks, follow the [TP/RDMA setup](DISTRIBUTED.md), passing this
GGUF with `-m` on both ranks and omitting `--ssd-streaming`. Each rank holds
about 81 GiB of main weights, plus context and runtime buffers. Both machines
need the complete GGUF on disk. A 256 GB or larger Mac can instead hold all
main weights; full residency has been tested on an M3 Ultra with 512 GB.

Q4 needs SSD streaming on smaller Macs, or a 512 GB Mac for full residency.
It does not fit resident TP across two 128 GB Macs. Download it with
`./download_model.sh ds41f-q4` and select `gguf/DeepSeek-V4.1-Flash-Q4.gguf`.
The download comes in two parts; the script joins and verifies them automatically.
Allow another 37 GiB of free disk space while joining. Rerun the command to resume an
interrupted download or join.

For the 1017 MXFP4 build, run:

```sh
./download_model.sh ds41f-mxfp4
```

The target downloads all nine standard GGUF shards, verifies each size and
SHA-256, and merges them into `gguf/DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf`.
DwarfStar's V4.1 loader needs this single file with page-aligned Engram tables;
the script restores the original 16 KiB alignment and verifies the original
whole-file checksum before updating `ds4flash.gguf`. The shard files are kept,
so allow about **935 GiB** for shards plus the merged output. Free space is
checked before downloading. Rerun the same command to resume downloads or an
interrupted merge; existing files and the previous default model are preserved
if verification fails. Q2 and MXFP4 use the 1017 checkpoint; Q4 remains the
previous release.

Large SSD prefills process layers in wide batches. Metal overlaps computation
with the next layer's reads; CUDA stages experts into its bounded device cache.
Short appends keep using the expert cache.
Resident and TP inference also batch continued prefills automatically.

For concurrent serving, see [session batching](SERVER.md#multiple-sessions).
Each slot needs its own context memory; start with `--ctx 4096` before
increasing both context and slot count. CUDA Q2 SSD mode batches up to eight
decode rows; CUDA network TP currently serves sessions in order.
[DSpark](SPECULATIVE_DECODING.md#deepseek-v41-flash-dspark) uses a
separate V4.1 support GGUF and currently requires one host. Pipeline execution
is not implemented for V4.1; vision requires Metal.

Scalar, batched and tensor-parallel execution are not numerically identical.
Q4 batched prefill shows a small probability-score loss on the short official
continuation test, with unchanged overall top-token agreement. See the
[QA results](../QA_BEFORE_RELEASES.md#17-deepseek-v41-flash) for details
and remaining differences.

For images, download the matching encoder and add it to the same command:

```sh
./download_model.sh ds41f-vision
./ds4-agent -m gguf/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --vision gguf/DeepSeek-V4.1-Flash-Vision.gguf
```

Vision works with SSD streaming, full residency and two-Mac TP. Pass the encoder
on both TP ranks. Use `/read image.png` in `ds4`, `view_image` in `ds4-agent`,
or the [server image API](SERVER.md#images). V4 Flash vision encoders do not
work with V4.1. See [conversion](../gguf-tools/README.md#convert-deepseek-v41-flash)
to build the GGUFs from safetensors.

## Qwen4-35B-A3B

The Metal CLI runs `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` directly. This
pack stores all routed expert matrices in Q4_K and the shared expert
matrices in BF16. Its 38.15 GiB BF16 n-gram table is read from disk on
demand. On a 64 GiB M1 Max, a 512-token context and a prefill chunk of
64 use 22.70 GiB of resident weights and about 0.32 GiB of context buffers.

```sh
make ds4
./ds4 -m /path/to/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --metal \
  --ctx 512 --prefill-chunk 64 --nothink --temp 0 -p "What is two plus two?"
```

In fast-math mode, Metal selects the Qwen4 prefill and verification
kernels on Apple Silicon Macs with GPU family Apple7 or later. These
kernels use 32-lane SIMD groups. Before using the direct or packed BF16
matrix tiles, DS4 runs a one-time check on the GPU. It compares each
tile's output on synthetic inputs bit for bit with the BF16 multi-GEMV
kernel and uses a fallback if the check fails.

The timings and full-model logit comparisons below were measured on M1
Max. Earlier builds used a dense BF16 kernel for eligible batches above
eight tokens on other Macs. That kernel sums in a different order, so
logits and generated tokens can differ from those earlier builds even when
the multi-GEMV check passes.

With resident weights, prefill batches of 8–23 tokens can use a 16-token
by 16-row kernel for single BF16 projections whose input width is
divisible by 256 and whose output row count is divisible by 16. The
kernel loads BF16 weights directly from the GGUF into SIMD registers.

At 24 tokens and above, Metal tiles single-matrix BF16 projections.
For projections with at least 128 output rows and
an input width divisible by 256, Metal packs FP32 activations and pairs
of BF16 weights. Each threadgroup computes 32 tokens by 16 output rows,
expanding the weights to FP32 in registers. Each SIMD group computes four
adjacent lane sums in the original column order. The groups exchange
their partial results once, pairing adjacent lane sums at each level.

The packed path reserves up to 16 MiB for activations and 32 MiB for
weights in a reusable scratch buffer. When the activations exceed
16 MiB, Metal processes the tokens in slices and packs the weights once
for the entire projection. Shapes outside the packing limits use the
four-token tiled kernel from `1b9b30d`.
`DS4_QWEN4_BF16_PREFILL_PACKED=0` disables the direct and packed tiles.
`DS4_QWEN4_BF16_PREFILL=0` disables all three tiled BF16 prefill
kernels. Safe math uses the existing projection kernels for each Mac.

On the resident Q4_K model, batches of 9–64 tokens can reuse routed
expert weights across up to four token/slot pairs. Each pair accumulates
its own gate, up and down projections in the original FP32 order. Batches
above 64 tokens use the existing expert matrix kernels.

On the 64 GiB M1 Max, the direct BF16 tile and the lower threshold for
expert reuse gave the following end-to-end prefill times against `3f13d3c`.
Each entry is the median of four interleaved runs per build after one
warm-up per build. Each run started a fresh process and session with
`--ctx-alloc 32897 --gen-tokens 32`. The 23-token prompt used the
repository README. The other prompts used `speed-bench/promessi_sposi.txt`.

| Input tokens | Prefill chunk | At `3f13d3c` | With direct BF16 tiles and expert reuse | Time saved |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1,024 | 0.146 s | 0.127 s | 12.8% |
| 9 | 1,024 | 0.173 s | 0.123 s | 28.9% |
| 16 | 1,024 | 0.253 s | 0.140 s | 44.7% |
| 23 | 1,024 | 0.335 s | 0.196 s | 41.4% |
| 1,024 | 16 | 15.529 s | 5.899 s | 62.0% |

Both builds produced identical FP32 logits across all 248,320 vocabulary
entries after each prompt and identical sequences of 32 greedy token IDs.
The last row measures 64 consecutive 16-token batches. With a normal
1,024-token chunk, only a final batch of 8–23 tokens takes the new path.

Extending a cached 1,024-token prefix from the same Italian text by 16
tokens took 0.216 s at `3f13d3c` and 0.095 s with the new kernels
(55.8% less time, four interleaved runs per build). Both builds used
`--prefill-chunk 1024`. The timing covers the 16 new tokens. The full
vocabulary logits after the extension and all 32 generated IDs matched.

For the 32,768-token sweep with full 1,024-token chunks, the last
consecutive runs took 85.97 s at `3f13d3c` and 85.41 s with the new
build. Timings across the session ranged from 70.86 to 85.97 s at
`3f13d3c` and from 85.41 to 95.89 s with the new build. All five
frontiers matched for full-vocabulary logits and 128 greedy IDs each.

On the 64 GiB M1 Max, `ds4-bench` measured the following end-to-end
prefill times against commit `5d34917` with the same GGUF. Each value is
the median of four alternating runs per build after a warm-up, starting
from an empty session on `speed-bench/promessi_sposi.txt` with
`--ctx-alloc 8192 --gen-tokens 16 --teacher-forced-decode`.

| Input tokens | Prefill chunk | At `5d34917` | With short-batch kernels | Time saved |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 1,024 | 0.370 s | 0.217 s | 41.4% |
| 43 | 1,024 | 0.451 s | 0.337 s | 25.4% |
| 64 | 1,024 | 0.598 s | 0.427 s | 28.6% |
| 512 | 64 | 4.084 s | 3.000 s | 26.6% |

The 512-token measurement uses eight 64-token batches. At 2,048 tokens
with a chunk of 1,024, two runs per build gave 5.312 s and 5.305 s.
Separate CLI runs
matched all 272 greedy token IDs and their top-eight log probabilities
with resident weights, plus eight tokens with SSD streaming. Raw FP32
logits matched bit for bit over the full vocabulary at 348 positions,
including batches on either side of the dispatch thresholds.

On a 64 GiB M1 Max with resident weights, a 753-token Italian prompt took
7.67 s to prefill at commit `8cfe3d3` and 4.25 s at `1b9b30d`
(44.6% less time). These are medians of four interleaved runs per build
with `--ctx 2048 --prefill-chunk 512 --nothink --temp 0 -n 64`.
All 64 generated tokens matched. A separate 106-position comparison found
bit-identical FP32 logits across the full vocabulary.

A second prompt used the first 7,500 characters of this repository's README
with an English summary request (1,909 input tokens). With `--ctx 4096`
and the same 512-token chunk, two runs per build gave median prefill times
of 22.56 s and 11.33 s (49.8% less time). The 16-token outputs matched.

A fresh comparison against `1b9b30d` measured the additional improvement
from packing on the same M1 Max and resident GGUF. Each row gives the
median CLI prefill time from interleaved runs with identical settings.

| Input tokens | Prefill chunk | Runs per build | At `1b9b30d` | With packing | Time saved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 753 | 512 | 6 | 4.16 s | 2.99 s | 28.2% |
| 753 | Automatic (753) | 2 | 3.97 s | 2.85 s | 28.3% |
| 1,909 | 512 | 2 | 10.56 s | 7.63 s | 27.7% |

Generated output matched within each configuration. On a separate
106-position sequence, all 248,320 FP32 vocabulary logits at each position
matched bit for bit in both batched prefill and single-token continuation.

On the same M1 Max, `ds4-bench` measured the additional prefill savings
from the 32-token threshold and slicing relative to `6def213`. Each
frontier started with an empty context, using `speed-bench/promessi_sposi.txt`
and `--ctx-alloc 8192 --teacher-forced-decode --gen-tokens 64`.
Times are medians of four interleaved runs per build after one warm-up per
build and frontier.

| Input tokens | Prefill chunk | At `6def213` | With short batches and slicing | Prefill time saved |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 4,096 | 0.705 s | 0.523 s | 25.8% |
| 2,048 | 1,024 | 6.991 s | 6.821 s | 2.4% |
| 4,096 | 4,096 | 19.166 s | 13.098 s | 31.7% |

Both builds produced identical logits for all 248,320 vocabulary entries
at all three frontiers. In separate greedy CLI runs, all 224 generated token
IDs and their top-eight log probabilities matched across five prompts
of 43 to 3,742 tokens. The gains depend on the batch size submitted to
Metal. A smaller `--prefill-chunk` can keep the activation panel below
16 MiB even on a long prompt.

The compact BF16 panels and revised reduction were also measured against
the preceding local build, which already used the 32-token threshold and
sliced activations. With 6,144 input tokens from the same text and
`--ctx-alloc 8192 --prefill-chunk 1024 --gen-tokens 32 --teacher-forced-decode`,
median prefill time fell from 18.66 s to 13.92 s (25.4% less time, four
interleaved runs per build). All 248,320 frontier logits matched. Separate
greedy runs on the five prompts above matched all 224 generated token IDs
and their top-eight log probabilities. Full FP32 vocabulary dumps also
matched byte for byte for batched prefill and single-token continuation.

With the same 1,024-token chunk, a separate `ds4-bench` sweep doubled
the context from 2,048 to 32,768 and decoded 128 teacher-forced tokens at
each frontier. Summing the five incremental prefill times gave 107.35 s
and 111.13 s on the preceding build, and 81.82 s and 92.03 s with
compact panels. The median fell from 109.24 s to 86.92 s (20.4%).
The paired runs saved 23.8% and 17.2%, with the build order reversed for
the second pair. Both builds produced identical full-vocabulary logits
at all five frontiers.

## Qwen3.8 Flash Next

`./download_model.sh qwen38-q2` downloads one **137.10 GiB** GGUF: 41.73 GiB
of main/MTP weights and 95.37 GiB of original BF16 n-grams kept on disk.
Its gate/up experts use IQ2_XXS; down experts use Q2_K with 640 logical inputs
padded to 768 in the weight file. It replaces the larger MXFP4-down IQ2 release.
For 64 GB Macs, start at 8K context with a 1,024-token prefill chunk; runtime
allocations add to the main weights, but the n-gram table is not mapped or
preloaded. Keep the GGUF on a fast local SSD.
The larger `qwen38-q4k` target uses 165.11 GiB on disk and 69.74 GiB for
resident weights, before runtime buffers.
This model runs on Metal and single-GPU CUDA, including DGX Spark.
The script links `ds4flash.gguf` to the combined GGUF:

```sh
./ds4 --ctx 8192 --prefill-chunk 1024
```

Add `--mtp` for speculation; no second file is needed.
See [Qwen setup](QWEN38_FLASH_NEXT.md)
for memory, conversion, vision, and sampling details.

Vision uses a separate encoder. `./download_model.sh qwen38-vision` downloads
llama.cpp's Q8_0 mmproj from
[ggml-org/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF);
pass it at runtime with `--vision`.

## GLM 5.3 Flash

| Target | Approximate file size | Use |
| --- | ---: | --- |
| `glm53-q2` | 90 GiB | One 128 GB Mac or DGX Spark; ROCm also supported |
| `glm53-q4` | 178 GiB | Larger Mac, two 128 GB Macs, or SSD streaming |
| `glm53-fp8` | 305 GiB | Packaged native weights only; inference not implemented |

```sh
./download_model.sh glm53-q2
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf --ctx 32768
```

GLM 5.3 Flash has recurrent KDA layers, sparse DSA attention, hyper-connections,
and a built-in MTP block. The Q2 file uses imatrix-guided IQ2_XXS gate/up and
Q2_K down experts. Q4 is the higher-precision alternative.

Q2 is close enough to a 128 GB machine's memory budget that other workloads
and context size matter. Follow the [Metal](METAL.md), [Spark](DGX_SPARK.md),
or [Strix Halo](STRIX_HALO.md) starting configuration for your host.

Ordinary decode is the default. Enable the embedded draft block with `--mtp`:

```sh
./ds4-agent -m gguf/GLM-5.3-Flash-Q2.gguf --mtp --ctx 50000
```

No second model file is needed. See [sampling behavior](SPECULATIVE_DECODING.md)
before choosing between the default opportunistic mode and exact sampling.

## Full GLM 5.3 and GLM 5.2

Full GLM 5.3 Q2 is about 197 GiB. Use a sufficiently large machine or streaming:

```sh
./download_model.sh glm53-full-q2
./ds4 --ssd-streaming
```

GLM 5.2 downloads are `glm-antirez-iq2xxs`, `glm-antirez-q2`,
`glm-antirez-q4`, and the 11-shard `glm-unsloth-q4`. They are much larger
than GLM 5.3 Flash; choose memory capacity before choosing the quantization.

GLM runs on Metal, CUDA and ROCm. The routed paths include IQ2_XXS, Q2_K, and
Q4_K, with additional mixed layouts supported by the tested GGUFs. Two-Mac
ownership-aware TP accepts IQ2_XXS, Q2_K, and Q4_K gate/up layouts; this does
not mean every Q4 model fits two 128 GB machines. Use a tested artifact, not
an arbitrary combination of supported tensor types.

GLM uses graph-selected prefill chunks and does not accept `--prefill-chunk`
or an external `--mtp-model`. It currently requires `--power 100`.
Directional steering is supported for GLM 5.3, not GLM 5.2.

## Vision

PNG and JPEG input works in the CLI, native agent, and HTTP server on Metal,
single-GPU CUDA, and ROCm. The encoder must match the model.
V4.1 Flash vision is currently Metal-only; its setup is [above](#deepseek-v41-flash).

### DeepSeek Flash Vision Experimental

Vision Experimental is a different language checkpoint from Flash 0731.
The main download includes its encoder:

```sh
./download_model.sh ds4f-vision-q2
./ds4 --vision gguf/DeepSeek-V4-Flash-Vision-Encoder.gguf
```

Larger targets are `ds4f-vision-q2-q4` and `ds4f-vision-mxfp4`.
`ds4f-vision-encoder` downloads just the encoder when the language GGUF is
already present. Vision Experimental has its own [DSpark drafter](SPECULATIVE_DECODING.md).

### GLM 5.3 Flash

The text GGUF stays the same. Download and add the encoder explicitly:

```sh
./download_model.sh glm53-vision
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf \
  --vision gguf/GLM-5.3-Flash-Vision-Encoder.gguf
```

Use `/read image.png` in `ds4`, or start `ds4-agent` with the same `--vision`
argument to enable `view_image`. Agent sessions containing images cannot yet
be saved with `/save`.

For two-Mac TP, pass the same encoder on both ranks. The coordinator encodes
the image and sends the projected visual tokens to the worker.
For HTTP image formats and limits, see [serving](SERVER.md#images).

### Qwen3.8 Flash Next

The text GGUF stays the same. Download and add the encoder explicitly:

```sh
./download_model.sh qwen38-vision
./ds4 --mtp \
  --vision gguf/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

The encoder is llama.cpp's Q8_0 mmproj conversion of the model's Qwen3-VL
tower. Use `/read image.png` in `ds4` or `image_url` parts over HTTP; see
[Qwen setup](QWEN38_FLASH_NEXT.md) for image limits and resize behavior.
