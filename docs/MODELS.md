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
./ds4 -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf \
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

Use the same script for MXFP4.

```sh
./download_model.sh ds41f-mxfp4
```

The target downloads all nine standard GGUF shards, verifies each size and
SHA-256, and merges them into `gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts.gguf`.
DwarfStar's V4.1 loader needs this single file with page-aligned Engram tables;
the script restores the original 16 KiB alignment and verifies the original
whole-file checksum before updating `ds4flash.gguf`. The shard files are kept,
so allow about **935 GiB** for shards plus the merged output. Free space is
checked before downloading. Rerun the same command to resume downloads or an
interrupted merge; existing files and the previous default model are preserved
if verification fails. Q2 and MXFP4 use the 1214 checkpoint. Q4 is unchanged.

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

For images on Metal, pick the encoder by the date in the language GGUF's
filename. Q2 and MXFP4 from the same release use the same 0.90 GiB encoder.
If you already have the language GGUF, you only need to download the encoder.

| Language GGUF | Download command | File to pass with `--vision` |
| --- | --- | --- |
| 1214 Q2 or MXFP4 | `./download_model.sh ds41f-vision` | `gguf/DeepSeek-V4.1-Flash-1214-Vision.gguf` |
| 1017 Q2 or MXFP4 | `./download_model.sh ds41f-vision-1017` | `gguf/DeepSeek-V4.1-Flash-1017-Vision.gguf` |
| Original release, including Q4 | `./download_model.sh ds41f-vision-original` | `gguf/DeepSeek-V4.1-Flash-Vision.gguf` |

For example, with the current Q2 download, run

```sh
./download_model.sh ds41f-vision
./ds4-agent -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --vision gguf/DeepSeek-V4.1-Flash-1214-Vision.gguf
```

Vision works with SSD streaming, full residency and two-Mac TP. Pass the encoder
on both TP ranks. Use `/read image.png` in `ds4`, `view_image` in `ds4-agent`,
or the [server image API](SERVER.md#images). V4 Flash vision encoders do not
work with V4.1. See [conversion](../gguf-tools/README.md#convert-deepseek-v41-flash)
to build the GGUFs from safetensors.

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

## Qwen4-35B-A3B

| Download | File size | Routed experts |
| --- | ---: | --- |
| `./download_model.sh qwen4-35b-q4k` | 61.70 GiB | Q4_K |
| `./download_model.sh qwen4-35b-bf16` | 105.91 GiB | BF16 (unquantized) |

Pick one, then run `./ds4`. Both files include the vision encoder, the MTP layer and the
38.15 GiB n-gram table. DwarfStar reads the table from disk by default.
See the [Qwen4 guide](QWEN4_35B.md) for memory use and quality checks.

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

## Mistral 5

The two NemoChonk previews are [Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(95B, 7B active) and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
(422B, 24B active). Both use the same code on Metal, CUDA and ROCm.
The agent and the HTTP server speak Mistral's native tool syntax.

If you have 128 GB, I would start with Nano and leave the experts in
MXFP4, the format Mistral ships. On a 64 GB Mac you can save almost 9 GiB
by converting just the down projections to Q2_K. This makes a surprisingly
small difference to the model. Quantizing the up projections as well is
quite a different story. See [the measurements](MISTRAL5.md).

Run `./download_model.sh mistral5` to see the choices without downloading
anything. For instance, on a 64 GB Mac I would run

```sh
./download_model.sh mistral5-nano-balanced
./ds4 --ctx 8192
```

Pick one GGUF from [Nano](https://huggingface.co/antirez/mistral-5-nano-gguf)
or [Flash](https://huggingface.co/antirez/mistral-5-flash-gguf). All seven
include Q8_0 dense projections, MTP and the model's BF16 image encoder.
Even `best` uses Q8_0 for the dense weights. It keeps both routed expert
matrices in Mistral's original MXFP4.

| Download target | Size | Expert up | Expert down |
| --- | ---: | --- | --- |
| `mistral5-nano-best` | 54.49 GiB | MXFP4 | MXFP4 |
| `mistral5-nano-balanced` | 45.66 GiB | MXFP4 | Q2_K |
| `mistral5-nano-compact` | 36.82 GiB | Q2_K | Q2_K |
| `mistral5-nano-smallest` | 33.76 GiB | IQ2_XXS | Q2_K |
| `mistral5-flash-best` | 226.32 GiB | MXFP4 | MXFP4 |
| `mistral5-flash-balanced` | 147.41 GiB | Q2_K | Q2_K |
| `mistral5-flash-smallest` | 133.75 GiB | IQ2_XXS | Q2_K |

Allow extra space for the context and working buffers. Even the smallest
Flash needs SSD streaming on a single 128 GB machine. I would start with
`mistral5-flash-balanced` there. It saves 79 GiB over `best`. If you want
to keep more experts in RAM, `smallest` saves another 14 GiB.

On Nano I would try `--mtp` first. The predictor is in the same file.
On the [short code test](MISTRAL5.md#generating-text-with-nano) we got
about 83 tokens/s on the M5 Max, 43 on DGX Spark and 40 on Strix Halo.
How much it helps depends on what you are generating.

### Converting the weights

Build DwarfStar for your machine first. To convert Nano, run the following
from the project directory with the Hugging Face CLI installed.

```sh
name=NemoChonk-Nano-95B-A7B-Preview
mkdir -p gguf
hf download "mistralai/$name" --local-dir "$name"
make -C gguf-tools quants-shared
python3 gguf-tools/mistral5_convert.py --src "$name" --quant q8_0 \
    --expert-quant mxfp4 --embed-vision --out "gguf/$name-Q8_0-MXFP4.gguf"
```

For Flash set `name=NemoChonk-Flash-422B-A24B-Preview` before downloading
and converting. For the smaller Nano change `--expert-quant` to
`mxfp4-q2_k` and use a different output name. For either two-bit recipe,
[calibrate the up projections](MISTRAL5.md#calibrating-the-two-bit-files).
The default without calibration is useful for comparisons but loses quality.

### Running it

```sh
# Nano on a Mac, with a picture.
./download_model.sh mistral5-nano-best
./ds4 --metal -m gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
    --ctx 32768 --image photo.jpg -p 'What can you see?'

# Flash on a DGX Spark with a calibrated file.
./download_model.sh mistral5-flash-balanced
./ds4 --cuda --ssd-streaming --ssd-streaming-cache-experts 8000 \
    -m gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf --ctx 8192
```

Use `--rocm` on a Strix Halo. The same model files work with `ds4-agent`
and `ds4-server`. The CLI, agent and server all find the image encoder
automatically. If you have an older text-only GGUF, use `--vision FILE`
with the matching encoder. An explicit `--vision` also overrides the
built-in one. Two-rank `--tensor-parallel` is available on Metal and CUDA.

For prefill the default batch is 2,048 tokens in memory and 4,096
with SSD streaming. On a single GPU we try smaller batches when
memory is tight. You can set the batch size with `--prefill-chunk`.
Smaller batches can involve a lot more disk reads. See the
[prefill measurements](MISTRAL5.md#prompt-processing).

The default reasoning effort is high. Use `--think-low` or `--think-max`
to change it. With `--nothink` we omit the reasoning request, but the
model can still decide to reason. Sampling defaults are temperature 1,
top-p 1 and min-p 0.05 on Nano and Flash. We found that this cuts down on
stray words in other languages, especially in long replies. You can try
Mistral's recommended setting with `--min-p 0.005`. Use `--temp 0` for
greedy decoding.

## Vision

PNG, JPEG, and WebP input works in the CLI, native agent, and HTTP server on Metal,
single-GPU CUDA, and ROCm. The encoder must match the model.
V4.1 Flash vision is currently Metal-only; its setup is [above](#deepseek-v41-flash).

### Qwen4-35B-A3B images

The [Q4 and BF16 downloads](#qwen4-35b-a3b) include the same BF16 encoder.
DwarfStar loads it at startup. Use `/read image.png` in the CLI or
`view_image` in the agent. The [server](SERVER.md#images) accepts images
with the same GGUF. You can omit `--vision` in all three cases.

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
