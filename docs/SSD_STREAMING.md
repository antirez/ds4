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

# PRO Q2 on a 128 GB Mac: usable for inspection, but slow.
./download_model.sh pro-q2-imatrix
./ds4 --ssd-streaming --ctx 32768 --nothink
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

Metal's GLM address cache can combine Q2_K gate/up projections with a Q4_K
down projection. Each projection keeps its own byte stride and kernel; the
shared intermediate is weighted SwiGLU output. This uses the same cache
lifetime, capacity checks, and fallback policy as homogeneous Q2_K/Q4_K.
It does not expand the supported layouts of CUDA or ROCm. Large prefills
may still choose full-layer streaming instead of the address cache.

`make test-glm-mixed-cache` compares mapped weights with file-backed cache
reads for decode and prefill. The mapped copy is zeroed during cached runs,
so silently falling back to mapped weights cannot pass the test.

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
