# Qwen4-35B-A3B SSD Streaming on CUDA

[README](../README.md) · [SSD streaming](SSD_STREAMING.md) · [Qwen4-35B](QWEN4_35B.md)

This branch adds routed-expert SSD streaming for Qwen4-35B-A3B on a single
CUDA GPU. Upstream streams Qwen4 on Metal only; on CUDA it loads the whole
model as resident. With streaming, the Q4_K model runs on a 16 GB card: the
non-routed weights stay in VRAM and the routed experts are served from a
VRAM cache backed by the GGUF in the OS page cache.

Greedy output is unchanged: every expert row reads the same weight bytes
with the same arithmetic as the resident path. On the test machine below,
every streamed variant generated the same 1000 tokens as upstream `main`.

## Usage

```sh
make CUDA_ARCH=sm_89          # your GPU's architecture
DS4_QWEN4_NO_VISION=1 DS4_CUDA_END_STREAM_SYNC=1 \
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --cuda --ssd-streaming \
      --ctx 32768 --prefill-chunk 1024
```

`ds4-server` takes the same flags. The expert cache is sized automatically
from the VRAM that is still free once the non-routed weights, the context
and the prefill buffers are allocated, minus 0.75 GiB for the compact
prefill copy. The startup log reports
it, for example `3669 experts cached in VRAM (6.05 GiB)`.

The host needs enough RAM to keep the routed experts in the page cache
(about 17 GiB for Q4_K), otherwise every cache miss becomes an SSD read.

## How it works

- **Cache.** Three VRAM arenas (gate, up, down) hold one expert per slot.
  Eviction is approximate LFU: the least used of a few randomly sampled
  slots, with recency as a tie breaker (`DS4_QWEN4_CACHE_POLICY=lru` for
  plain LRU).
- **Direct DMA.** The routed expert tensors of each layer are page-locked in
  place with `cudaHostRegister` on first use, so a miss is one DMA from the
  model mapping. If registration fails, misses go through pinned staging
  buffers filled by a small thread pool (`DS4_QWEN4_COPY_THREADS`).
- **Decode, zero-copy** (default). A VRAM table holds, for every
  (layer, expert), the address of its weights: a cache slot when the
  expert is resident, otherwise the device-mapped model, read by the kernel
  over PCIe. One kernel resolves the router's choice through the table and
  counts uses, so a layer needs no host work and no synchronization. Once per
  token, after the last layer is queued, the host reads the counters and
  promotes up to 48 hot experts into slots on a side stream
  (`DS4_QWEN4_ZC_PROMOTE`).
- **Decode, host path** (`DS4_QWEN4_ZC=0`). The host reads the router
  selection by polling mapped memory, copies the misses into slots and runs
  the unchanged resident kernels with the arenas as expert tensors.
- **Prefill** copies the distinct experts of each chunk into a compact
  buffer and uses the resident batched kernels.
- **No mid-token flush.** `ds4_gpu_flush_commands()` is a device-wide
  synchronization on CUDA, so the early flush that helps Metal only stalls
  the host; it is skipped when streaming on CUDA
  (`DS4_QWEN4_FLUSH_LAYER=N` still forces one). Resident CUDA is unchanged.
- **`DS4_QWEN4_NO_VISION=1`** leaves the built-in vision encoder unmapped.
  On CUDA it would take 0.84 GiB of VRAM that the expert cache can use;
  `/read image.png` then fails with `vision encoder is not loaded`.

## Measurements

Test machine: RTX 4080 SUPER 16 GB (driver 617.42), Core i5-12600K,
37 GiB of RAM given to WSL2 (kernel 6.18), model on a local NVMe SSD,
`Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`, page cache warm.

Each run generates 1000 tokens greedily with `--ctx 32768 --nothink
--temp 0 --prefill-chunk 1024` from the same prompt; the table reports the
generation speed printed by `ds4`. Runs of different variants were
interleaved.

| Build and settings | Runs (tokens/s) | Median |
| --- | --- | ---: |
| upstream `main` (`e87db23`), resident: the model does not fit and spills to host memory | 2.23 | 2.23 |
| this branch, `--ssd-streaming`, `DS4_QWEN4_NO_VISION=1 DS4_CUDA_END_STREAM_SYNC=1` | 61.50 61.94 62.89 57.49¹ 62.52 62.48 62.61 62.54 62.89 | 62.52 |
| same, `DS4_QWEN4_ZC=0` (host decode path) | 63.29 60.24 64.41 63.40 61.13 61.25 60.58 60.14 60.51 | 61.13 |
| same as the first row of this branch, vision encoder loaded | 58.35 58.65 58.87 | 58.65 |
| `--ssd-streaming` only, no environment variables | 57.69 58.91 57.90 | 57.90 |

¹ First run of its series.

All the rows of this branch produced the same 1000 tokens as upstream `main`.
Zero-copy decode is about 2% faster than the host path in the median and
varies less; the vision encoder costs about 6%, because its 0.84 GiB of
VRAM would otherwise hold about 500 more experts.

Checks run on this branch: `make cuda-regression` passes, and a 64-token
generation is identical to upstream `main` with zero-copy on, with
`DS4_QWEN4_ZC=0`, and with the vision encoder loaded. With
`DS4_QWEN4_NO_VISION=1`, `/read` of an image fails with
`vision encoder is not loaded`; without it the image is read.

`ds4-bench` on the same machine, `--prompt-file speed-bench/promessi_sposi.txt
--ctx-start 2048 --ctx-max 14336 --step-incr 4096 --gen-tokens 128
--prefill-chunk 1024`; this branch with the environment variables of the
first row above, upstream `main` resident:

| Frontier | Prefill t/s: this branch / `DS4_QWEN4_ZC=0` / upstream | Generation t/s: this branch / `DS4_QWEN4_ZC=0` / upstream |
| ---: | ---: | ---: |
| 2048 | 670 / 683 / 110 | 64.3 / 63.8 / 2.23 |
| 6144 | 1307 / 1418 / 110 | 64.2 / 62.4 / 2.23 |
| 10240 | 1552 / 1641 / 111 | 70.6 / 61.2 / 2.23 |
| 14336 | 1576 / 1642 / 112 | 71.5 / 61.3 / 2.24 |

With `--dump-frontier-logits-dir`, the full logits (248,320 values) at every
frontier are bit-identical to upstream `main`, with zero-copy on and off.
`make cpu` still builds without warnings.

## Options

| Variable | Default | Effect |
| --- | --- | --- |
| `DS4_QWEN4_NO_VISION=1` | off | do not load the vision encoder (more expert cache) |
| `DS4_QWEN4_ZC=0` | on | use the host decode path instead of zero-copy |
| `DS4_QWEN4_ZC_PROMOTE=N` | 48 | experts promoted per token in zero-copy decode |
| `DS4_QWEN4_ZC_LATE=0` | on | promote at the start of the next token instead of after the last layer |
| `DS4_QWEN4_CACHE_POLICY=lru` | sampled LFU | plain LRU eviction |
| `DS4_QWEN4_REGISTER=0` | on | do not page-lock the model; misses use staging buffers |
| `DS4_QWEN4_COPY_THREADS=N` | 4 | threads filling the staging buffers |
| `DS4_QWEN4_POLL=0` | on | read the router selection with a stream synchronization |
| `DS4_QWEN4_CUDA_CACHE_GB=X` | auto | cap the expert cache |
| `DS4_QWEN4_CUDA_RESERVE_GB=X` | 0.75 | VRAM kept outside the cache |
| `DS4_QWEN4_STREAM_STATS=1` | off | print hit rate and timing every 4000 calls |

`DS4_CUDA_END_STREAM_SYNC=1` is an upstream option, used in the
measurements above.

## Limits

- Single CUDA GPU only; ROCm and multi-GPU streaming are not supported.
- Tested on one machine (above), under WSL2, with the Q4_K GGUF only. The
  BF16 GGUF and native Linux are untested.
- `--mtp` works with streaming: 1000 greedy tokens are identical with and
  without it, and generation goes from 56.9 / 57.2 to 82.5 / 80.7 t/s (same
  command as above, `--prefill-chunk 1024 --ctx 32768`). The MTP verification
  steps (two rows) use the host path; extending zero-copy to them was slower
  (-24%), so it stays off.
- Speed depends on how much of the routed experts fit in VRAM and on PCIe
  bandwidth.

## Related work

- Upstream PR #1403 caches Qwen4 decode weights and routed experts on CUDA
  for GPUs where the model fits.
- [neutronstar](https://github.com/giannisanni/neutronstar) streams GLM and
  DeepSeek experts on a 16 GB CUDA card with LFU caching and prefetch.
