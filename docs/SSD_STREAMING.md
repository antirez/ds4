# Models Larger Than RAM

[README](../README.md)

Use resident inference when the model and runtime fit: it is faster.
SSD streaming keeps a bounded cache of routed experts and reads missing
experts from the GGUF. It trades speed for capacity; it does not remove the
memory needed for other weights, activations, scratch, and the context.

Metal supports streaming for DeepSeek, GLM, [Qwen3.8](QWEN38_FLASH_NEXT.md)
and both the Q4 and BF16 versions of [Qwen4-35B](QWEN4_35B.md). On Qwen4
the vision encoder stays in memory. The n-gram table stays on disk unless
you pass `--ngrams-in-ram`.
CUDA has streaming paths too, and ROCm supports GLM 5.2/5.3 streaming.
Do not infer support for every model
and tensor layout from the existence of the flag.

[Mistral 5 Nano and Flash](MISTRAL5.md#ssd-streaming-on-nano-and-flash)
support streaming on Metal, CUDA and ROCm. Use a local SSD. On Linux
the expert reader tries direct I/O automatically and falls back to
buffered reads if necessary.

## Which expert loaders use the Linux optimizations?

The extra host cache and grouped SSD reads are independent. This table
covers routed expert misses on the single-GPU paths. It excludes shared
experts, resident layers, whole-layer prefetch and auxiliary files.

| Model | Host cache on discrete CUDA | Linux io_uring |
| --- | --- | --- |
| DeepSeek V4 Flash, V4 Pro and V4.1 Flash | Yes | Selected reads |
| GLM 5.2, 5.3 and 5.3 Flash | No | Selected reads |
| Mistral 5 Nano and Flash | Yes | Demand reads |
| Qwen | No | No |

DeepSeek and GLM selected reads use the CUDA selected-expert loader
or the ROCm read pool. Mistral 5 uses the common Linux reader for
up/down pairs and keeps its speculative read-ahead separate. Coverage depends on tensor layout and phase. For example, ROCm
GLM Q4_K prefill can map an entire layer instead. A queue startup
message only confirms setup. Check for nonzero completed reads in
the shutdown profile. The Mistral 5 Mini and Qwen mini test shapes
do not enable the extra host cache.

## Start with the automatic budget

```sh
./ds4 -m ds4flash.gguf --ssd-streaming
```

The startup report shows the effective cache, resident layers where applicable,
and memory requirements. Prefer the automatic budget for a first run. Use a
local SSD and leave memory for the OS and other applications.

Examples:

```sh
# Flash Q2 on a smaller Mac.
./download_model.sh ds4f-q2
./ds4 --ssd-streaming --ctx 32768 --nothink

# GLM 5.3 Flash Q4 on a 128 GB Mac.
./download_model.sh glm53-q4
./ds4 --ssd-streaming --ctx 4096

# V4.1 Flash on one 128 GB machine.
./download_model.sh ds41f-tq2
./ds4 --ssd-streaming --ctx 32768
```

Generation is usually more sensitive to cache misses than prefill. A large
model that starts successfully can still be too slow for interactive work.
Use a short generation before committing to a long task.

## Adjusting the cache

To leave more room for context or other sessions:

```sh
./ds4 --ssd-streaming --ssd-streaming-cache-experts 32GB
```

A byte budget is a target, not a guaranteed allocation. DwarfStar reserves
routed-prefill headroom and fits the cache to the remaining model, graph,
context, and backend budget. The effective value may be smaller than requested.
Non-routed weights and KV state are additional to that expert-cache budget.

A plain number, such as `--ssd-streaming-cache-experts 4000`, requests dynamic
expert slots rather than a byte budget. It is also subject to memory limits.

By default, GLM spends the cache budget on selected experts across all layers.
`--ssd-streaming-full-layers N` reserves full routed prefix layers instead.
Metal also keeps the non-routed weights resident when it can; they are needed
by every token, and paging them back in delays generation after a prompt.
An oversized expert cache can displace those weights and slow decoding.
More cache helps only while the rest of the working set still fits.

More context and more server sessions consume more memory. Metal GLM budgeting
includes planned and already resident sessions; a request can still be refused
when its mandatory allocations cannot fit. Disabling the memory guard is not
a remedy for insufficient RAM.

Leave expert preloading enabled for normal use. `--ssd-streaming-cold` and
`--ssd-streaming-preload-experts N` are mainly useful for controlled measurements.
See [benchmarking](PERFORMANCE.md) and the [release QA guide](../QA_BEFORE_RELEASES.md).

## V4.1 Flash on Metal

On a single Mac, a long prompt can be quite a bit faster per token than a
short one. Once we have read a layer we can use it for thousands of tokens.
With the same layer in memory we also process the last few rows of the prompt,
keeping the same batch sizes and order of operations they had on their own.

The prefill reserve in the startup report usually fits two layers of experts.
While Metal runs one, we read the next one straight into the other buffer,
reusing any experts already in the cache. With a short prompt many experts
will never be used. Here we collect the choices for all the rows in a batch
and read just the missing experts. We can also start part of the next read
early, by running the next layer's router on the current layer's input to
the feed-forward network.

The progress bar counts work across layers. For example, on a single pass
over 1,916 tokens, 75% means we finished 30 of the 40 layers. The rate is
the average since the start of the prompt. Layers can take different amounts
of time, depending on how much they have to read and how much work they do.

During generation we can keep more experts in the memory reserved for
prefill. We give that memory back before the next layer sweep. Very short
appends can use the same path as generation and keep the cache warm.

When disk reads per token are high, we ask macOS to read ahead for up to
four likely experts in the next layer. On both Q2 and MXFP4 we start the
confirmed reads first, so they can run while Metal computes the shared
expert. As the file warms up we stop predicting. A wrong prediction can
cost an extra read. Only the real router selects the six experts and their
weights, in prefill and in generation.

We can also start work on the six confirmed experts before the last read
finishes. We submit the ones in memory together with the shared expert.
As soon as both input matrices of another expert arrive, Metal can compute
its activation while we read the output matrix. If several are ready we
submit them together. Each result goes into its original slot, so the order
in which the reads finish has no effect on the sum.

If the first few experts in router order are in memory, we start the
output projection too. We stop at the first missing expert, save each GPU
lane's running sum and resume there once the remaining weights are ready.

For comparisons, set `DS4_METAL_V41_SSD_LOOKAHEAD=0` to disable prediction
or `DS4_METAL_V41_SSD_LOOKAHEAD=1` to force it during streamed decode.
`DS4_METAL_DISABLE_V41_STREAM_PAIRS=1` disables the progressive dispatch.
`DS4_METAL_STREAMING_EXPERT_SPLIT_PROFILE=1` shows how many groups we
submitted per layer and how many leading slots ran the output projection
early. Use `make test-v41-ssd-pairs V41_GGUF=path/to/model.gguf` to compare
all the logits with and without progressive dispatch.
`DS4_METAL_DISABLE_V41_DIRECT_PREFILL=1` uses the older memory-mapped
layer reads. Unset the variables to restore the defaults.

## CUDA expert reads

DeepSeek V4.1 CUDA prefill reads selected experts in file order and combines
adjacent reads by default, instead of prefetching every expert in the next
layer. Single-token decode keeps the original read order, which avoids a
slowdown with small expert caches.

On a DGX Spark, once the router has selected the six experts, the GPU runs
the shared expert on a separate CUDA stream. Meanwhile the CPU reads any
missing experts from the SSD. This works by default for both V4.1 Flash Q2
and MXFP4 and needs no extra reads.

For comparisons on other storage or workloads,
`DS4_CUDA_ENABLE_SSD_PREFETCH=1` restores whole-next-layer prefetch.
`DS4_CUDA_DISABLE_SSD_SORT_SELECTED_READS=1` restores the original selected-read
order. Set both to reproduce the previous policy.
`DS4_CUDA_DISABLE_SSD_PREFETCH=1` still overrides prefetch enablement.
For experiments, `DS4_CUDA_SSD_SORT_SELECTED_READS=1` also orders single-token
loads; the explicit sort-disable switch takes precedence.
Unset that old experimental sort flag to use the new prefill-only default.
These switches use presence semantics: unset them to return to the default;
setting a switch to `0` still enables it.

### Optional host cache on Linux CUDA

On one discrete NVIDIA GPU, the Mistral 5 Nano and Flash loaders and
the DeepSeek V4 and V4.1 selected-expert loaders can keep a second copy
of recently requested experts in system RAM. This is off by default.
For example, with 12 GiB of VRAM budget and another 12 GiB of RAM
available, run

```sh
DS4_SSD_RAM_CACHE_GB=12 DS4_SSD_RAM_PROFILE=1 ./ds4 \
  -m ds4flash.gguf --cuda --ssd-streaming --ssd-streaming-cache-experts 12GB \
  --ctx 4096 --prefill-chunk 64 --temp 0 -p 'Explain a cache hit.' -n 128
```

The two budgets are independent. The RAM limit includes the lookup table,
LRU and alignment padding. Each engine starts with an empty cache shared
by its sessions. GPU hits take precedence. On a RAM hit, ds4 uploads
the original packed weights and skips the file read. The router and the
order of the calculations stay the same. Outlier DeepSeek layers outside
the main size class use the existing reader. Whole-layer prefetch has its
own buffers.

By default DeepSeek reads into pinned staging buffers. With the host cache enabled,
one helper thread copies a miss into RAM while the GPU uploads the same
bytes and the reader can start the next read. The loader waits before
reusing that buffer or publishing the batch. If the thread cannot start,
the loader copies inline. A RAM hit still requires copying back to a
staging buffer unless that slot is registered. The helper can reduce elapsed time but costs CPU time.
Mistral 5 reads directly into padded up/down slots with either reader.
A confirmed read-ahead prediction can also supply the data for a fill.

- `DS4_SSD_RAM_CACHE_MODE=all` fills on demand during both prompt processing
  and generation. This is the default when you specify a RAM budget.
- `DS4_SSD_RAM_CACHE_MODE=decode` admits new experts only during generation.
  Later prompts can reuse those experts. Mixed prompt and decode batches
  can reuse entries but do not add new ones in this mode.
- `DS4_SSD_RAM_CACHE_MODE=second` works on DeepSeek V4, V4.1 and Mistral 5 Nano and Flash.
  The first request for a layer and expert after a GPU miss marks the
  existing index without allocating a host slot. The next such request
  reads the weights again and stores them. The third can hit RAM.
  Prompt and generation share this history. A batch counts each distinct
  expert once per layer request. Eviction resets the count for that key.
- `DS4_SSD_RAM_CACHE_GB=0` disables the cache.

`DS4_CUDA_SSD_RAM_PIN_MB` registers part of the existing host cache with
CUDA. DeepSeek requires `second` mode. Mistral 5 accepts any admission
mode. For example, to
register up to 4 GiB of a 12 GiB cache, run

```sh
DS4_SSD_RAM_CACHE_GB=12 DS4_SSD_RAM_CACHE_MODE=second \
DS4_CUDA_SSD_RAM_PIN_MB=4096 DS4_SSD_RAM_PROFILE=1 ./ds4 \
  -m ds4flash.gguf --cuda --ssd-streaming --ssd-streaming-cache-experts 12GB \
  --ctx 4096 --prefill-chunk 64 --temp 0 -p 'Explain a cache hit.' -n 128
```

The limit is in MiB, rounded down to whole slots and capped at the
pool size. Zero or unset leaves the pool pageable. Registered
slots upload directly to VRAM. Registration can increase startup time and makes
those pages unavailable for swapping until engine shutdown. On startup,
ds4 skips registration if the full cache would leave less than 4 GiB of
estimated available RAM or if CUDA refuses it. This check cannot predict
later memory use. Leave the option unset on memory-constrained systems.

For DeepSeek with `second` and a pin budget, set `DS4_CUDA_SSD_RAM_READ=1` to read
eligible matrices into registered host slots using Linux `O_DIRECT`.
CUDA then uploads the payload from that slot. This still transfers
weights over PCIe. The loader reserves up to three extra 4 KiB pages per
expert within the host budget for aligned reads. This can slightly reduce
the number of slots. It uses the staged path for unregistered rows,
unsupported alignment, partial matrices or a failed direct read. Setting
`DS4_CUDA_NO_DIRECT_IO` disables the optimization.

Leave room for the rest of the process and the OS. An invalid budget or
mode, a failed allocation, or less than 1 GiB of estimated headroom at
startup disables this optional cache. Memory use can still grow as the
process touches the reserved pages. The extra host cache is disabled for multi-GPU
execution, integrated GPUs, DGX Spark, Metal and ROCm.

Set `DS4_SSD_RAM_PROFILE=1` to print the counters at engine shutdown.
`ram_hits` and `ram_misses` count lookups after the GPU cache. The
`prefill_hits`, `decode_hits`, `prefill_fills` and `decode_fills` counters
separate reuse and new reservations by phase. `ram_saved_bytes` counts
logical weight bytes served from RAM. For successful DeepSeek runs,
multiply the sum of both fill counts by the packed expert size to
estimate bytes copied into the cache. Add `ram_saved_bytes` for the
reverse copies into staging buffers. Subtract `ram_direct_bytes` for
direct uploads on hits and `ram_read_bytes` for direct fills when present.
On Mistral 5, `ram_read_bytes` counts demand reads into host slots
(including buffered reads), and `ram_direct_bytes` counts hits uploaded
from registered slots. These counters exclude alignment padding. This excludes GPU transfers and
other memory traffic. Read-ahead and the filesystem
cache can make physical disk traffic quite different. Compare both
prefill and generation speeds on the same input before choosing a budget.

Run `make test-ssd-ram` for the index and `make test-cuda-ssd-cache` for the
CUDA read and rollback tests. With the CUDA CLI and benchmark built,
`python3 tests/test_ssd_ram.py MODEL.gguf PROMPT.txt` compares full logits
and scores a fixed continuation under each supported setting. Supply at least
32 tokens and enough memory for a 12 GiB host cache. The test deliberately
uses only 512 GPU slots to exercise eviction. For Mistral 5 Flash, append
`--flash` to use 128 GPU slots. The test sets `DS4_CUDA_NO_Q8_F16_CACHE=1`
and `DS4_CUDA_NO_Q8_F32_CACHE=1` for every run. Otherwise, changes in
free VRAM can change which Q8 tensors use expanded weights.

### Optional Linux io_uring for selected experts

Set `DS4_SSD_URING=8` to group reads on Linux CUDA or ROCm. The reader
uses the existing staging buffers, so it does not require separate
host and GPU memory. It reserves no
additional expert cache. Keep the same GPU cache budget when comparing
readers. For example, on CUDA with no additional host cache:

```sh
DS4_SSD_URING=8 DS4_SSD_PROFILE=1 ./ds4 \
  -m ds4flash.gguf --cuda --ssd-streaming --ssd-streaming-cache-experts 12GB \
  --ctx 4096 --temp 0 --nothink -p 'Explain a cache hit.' -n 128
```

Use `--rocm` for ROCm. Values 1 to 16 limit application reads per group.
Linux may split each read into many block requests. Zero explicitly
disables the ring. When unset, the default is the original reader.

The common reader owns alignment, submission, completion and retries.
Each loader chooses destinations and handles GPU synchronization.
Mistral 5 uses one queue per graph on Linux CUDA and ROCm. Its prompt
worker fills one half of the staging area during uploads from the other
half. Decode uploads each completed matrix to its assigned slot. For
DeepSeek and GLM, CUDA can have four staging buffers in flight, plus eligible registered
slots. It starts uploads as reads finish. Staged fills that also need to
populate a host cache keep their existing copy path. On ROCm one worker
borrows the pool's buffers, up to `DS4_ROCM_STREAM_READ_WORKERS`, and
uploads each group before reusing them. This can trade CPU parallelism
for fewer submissions. Measure both modes on the target machine.

The standard build uses the Linux kernel interface without liburing.
Missing headers, setup denial or disabled direct I/O keep the existing
`pread` path. Reads that would cross the file or buffer boundary after
alignment use the ordinary loader. After a short or unsubmitted read,
the reader retries the payload through the buffered descriptor and
retires the queue. It drains all accepted reads even on error.
`DS4_SSD_PROFILE=1` or `DS4_SSD_RAM_PROFILE=1` reports groups, completed
ring reads, bytes including alignment padding, peak submissions per
group and retries at shutdown. CPU and Metal are unchanged.

Run `make test-uring` to test the Linux queue. The test reports a skip
when setup is unavailable. To exercise CUDA upload and rollback with
synthetic experts, run

```sh
DS4_SSD_URING=8 DS4_SSD_PROFILE=1 make test-cuda-ssd-cache
DS4_CUDA_SSD_RAM_PIN_MB=32 DS4_SSD_URING=8 DS4_SSD_RAM_PROFILE=1 \
  make test-cuda-ssd-cache
```

## M5 Max measurements

On a 128 GB M5 Max, with automatic cache sizing and no speculative decoding:

| Model | Initial prefill | Continued prefill | Generation after each | Runs |
| --- | ---: | ---: | ---: | --- |
| GLM 5.3 Flash Q4_K, 177.77 GiB | 121 t/s | 104 t/s | 11.9 / 14.9 t/s | Three-run median |
| DeepSeek Flash Vision Exp MXFP4, 145.26 GiB | 300 t/s | 263 t/s | 11.9 / 19.3 t/s | Single run |

September 6, 2026. GLM used a 2K prompt and a 1K append; DeepSeek used 8K
and a 4K append. Both generated 128 tokens at each frontier. DeepSeek's latest
run uses an 86.2 GiB expert cache and updated eviction priorities; it is not
directly comparable to the earlier 64-token measurement. Generation includes
the first-token wait. Cache reuse depends on the prompt, so these are
workload references, not a speed
guarantee for every model larger than RAM.

Full GLM 5.3 IQ2_XXS (196.58 GiB) also benefits from caching short tool-result
prompts. With an 8K context and a 61.35 GiB effective expert cache, a 16-token
append fell from 30.8 to 2.9 seconds; generation afterward rose from 4.09 to
5.11 t/s (three-run medians, 64 generated tokens). All compared logits and
generated text were identical. This is a short-append improvement, not an
equivalent gain in initial prefill or every generation workload.
