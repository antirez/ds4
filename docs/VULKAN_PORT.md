# Vulkan on Linux / Apple Silicon

The Vulkan backend is part of the standard DwarfStar engine. `make vulkan`
builds `ds4`, `ds4-server`, `ds4-bench`, `ds4-eval` and `ds4-agent`, with Vulkan
as their default backend. Model selection uses the usual `ds4flash.gguf` link
or an explicit `-m FILE`.

The current targets are **Qwen3.8 Flash Next Q2** and **Qwen4-35B-A3B**
(IQ2_XXS/Q2_K, Q4_K with Q4_K or MXFP4 down projections, and BF16) on Apple
Silicon Macs running Linux with the Aurora stack: the
[`aurora-silicon/linux`](https://github.com/aurora-silicon/linux)
(`linux-aurora`) kernel and the Borealis Mesa Vulkan driver from
[`aurora-silicon/mesa`](https://github.com/aurora-silicon/mesa) (`aurora-dev-mesa`).
Vision (Qwen3.8 with its separate encoder, Qwen4-35B-A3B with the
encoder built into its GGUF) and SSD streaming of routed experts (single-file GGUFs) are
included. Other model families and multi-device execution are not implemented
by this backend. Qwen's disk-only and `--ngrams-in-ram` BF16 n-gram reads use
the existing engine implementation.

## Build and run

Install a C compiler, make, Vulkan headers/loader and `glslc` (shaderc), and
run the Aurora stack ([`aurora-silicon/linux`](https://github.com/aurora-silicon/linux)
and [`aurora-silicon/mesa`](https://github.com/aurora-silicon/mesa)). Borealis supplies
the cooperative matrices that the fast prefill kernels use. From the
repository:

```sh
make -j4 vulkan
./ds4 \
  --model gguf/Qwen3.8-Flash-Next-Q2.gguf \
  --backend vulkan --ctx 8192 --prefill-chunk 1024 \
  --nothink -p 'What is 2 + 2?' -n 64

# Qwen4-35B-A3B (22.71 GiB resident weights ahead of the 38.15 GiB n-gram table,
# plus its 0.84 GiB built-in vision encoder):
./ds4 \
  --model gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
  --backend vulkan --ctx 8192 -p 'Explain why the sky is blue.'
```

When the Aurora GPU kernel module is loaded, the backend selects the Borealis
driver manifest under `/opt/aurora-dev/mesa`. Explicit `VK_DRIVER_FILES`,
`VK_ICD_FILENAMES` and `VK_ADD_DRIVER_FILES` retain their usual meaning.
Without the package the Vulkan loader picks whatever driver is installed,
which is not a supported configuration. The backend also pins itself to the
performance cores, which cuts host-side submission latency;
`DS4_VK_NO_PCORE_PIN=1` turns that off. All five binaries use these settings.

Use `make vulkan` when switching from another backend: it forces the common
objects to rebuild with the right backend configuration, following the CUDA
and ROCm build entry points. For incremental development after switching,
use `make VULKAN=1 ds4` (or another standard target).

Keep the compiled `vulkan/*.spv` directory beside the executables. Shaders are
located relative to the executable, including executables under `tests/`, so
launching from another working directory works. `DS4_VK_SHADER_DIR` can select
an explicit shader directory. `DS4_VK_TRACE=1` reports pipeline creation.

Embedded MTP uses the usual `--mtp` option. The server and agent use the same
session, tokenizer, prompt, checkpoint and n-gram paths as the other backends.
Use `--backend vulkan` with their normal options; no Vulkan-specific frontend
or public tensor interface is introduced.
For the resident Q2 HTTP server on the 64 GB M1 Max, see the
[server command and streaming request](SERVER.md#qwen-on-linux--apple-silicon).

For desktop responsiveness, use `--power 90 --prefill-chunk 128`. Vulkan then
submits shorter command batches and inserts idle time based on measured fence
intervals. `90` is an approximate duty-cycle target for inference, not a hard
limit on total GPU utilization or electrical power. A lower value such as
`80` leaves more room for the compositor. Smaller prefill chunks reduce long
individual kernel bursts. The CLI/agent `/power 90` command changes the target
live; `--power 100` retains unrestricted batching.

## Experimental Qwen4 adaptive requantization

Use `--qwen-refit` with a resident Qwen4-35B-A3B model and the matching
single-file BF16 GGUF. The 40 trunk layers must all use the same routed
expert recipe, either Q4_K throughout or IQ2_XXS gate/up with Q2_K down.
The [optional Q8_0 projections](QWEN4_35B.md#faster-decode-with-optional-q8_0-projections)
remain fixed. Startup checks tensor shapes, types and router weights.
SSD expert streaming and MXFP4 down projections are incompatible with this
option. N-grams still use the normal disk or RAM policy.

```sh
./ds4 --backend vulkan \
  -m gguf/Qwen4-35B-A3B-IQ2_XXS-Q2_K-Routed-BF16.gguf \
  --qwen-refit gguf/Qwen4-35B-A3B-BF16.gguf \
  --ctx 8192 --nothink -p 'Explain the convergence of Newton’s method.' -n 512
```

All five frontends accept the option. Use a dedicated process for one
workload. Updates affect every session in that engine and survive chat
resets. Restart the process to restore the original weights. Both files
remain read-only. Async timing can change greedy output between runs.
Existing recurrent state and KV entries keep their earlier activations.
Avoid reusing saved checkpoints across experiments.

- During prefill and decode, Vulkan tracks the mean squared inputs of each
  selected expert in the 40 trunk layers. Gate and up share 2,048 channels.
  Down uses 512 post-SwiGLU channels. The moving average has a half-life
  of 32 expert hits. Each batch contributes its mean with the corresponding
  combined weight. The shared experts and MTP layer remain unchanged.
- After 32 hits, the scheduler ranks experts by recent routing frequency
  and cosine distance from the last fit, giving layers 0–11 a 1.5× priority.
  It uses a uniform reference for the first fit because the GGUF omits
  the original calibration vectors. The minimum cosine distance is 0.08.
- Up to three low-priority CPU threads each read 6 MiB of BF16 weights per
  job. The extra working memory is about 212 MiB plus file cache.
- The fit samples five candidates from each offline quantizer's search
  range. Q4_K also tests neighboring 6-bit scales and minima after rounding
  the two shared scales to FP16. IQ2_XXS uses the live channel importance for
  sign selection and codebook search. Its error calculation uses the same
  grid and sign parity as the Vulkan shader. Each 256-weight block keeps
  the encoding with lower activation-weighted squared error.
- For IQ2_XXS/Q2_K the worker unpacks just the selected expert into scratch
  space. Repeated updates compare against the latest resident weights.
  Publication restores the interleaved gate/up and Compact224 down layouts
  wherever they are active. The original GGUF layout also works.
- After the normal Vulkan fence at the end of a forward pass, the engine
  copies completed triplets into the coherent resident weight buffer.
  This preserves device addresses across both prefill and decode. A
  snapshot that has drifted by more than 0.20 is discarded. A failed
  read disables further refits and leaves the last published weights usable.

At exit, `published` counts applied gate/up/down updates that changed at
least one block. `distinct` counts unique (layer, expert) pairs, so
`published - distinct` gives repeat adaptations. `stale` counts discarded
snapshots and `unchanged` counts fits that retained every block. Neither
counter includes unfinished jobs at shutdown.

In the default block mode, each update compares activation-weighted squared reconstruction error
against BF16 across all 12,288 blocks of the triplet on the same snapshot.
`mean_reduction` averages the percentage decrease per applied update.
`pooled_reduction` computes the percentage decrease in the sum of errors.
Both display zero if nothing was applied. Set `DS4_QWEN_REFIT_TRACE=1` for
one stderr line per update with layer, expert, hit count, changed blocks
and errors before and after the fit.

Lower reconstruction error does not guarantee better model accuracy.
Use the [Qwen4 topic benchmark](../gguf-tools/quality-testing/README.md#local-qwen4-topic-benchmark)
to compare continuation scores and refit counts against local BF16.
Pass `--long` to that benchmark for prompts from 2K to 16K tokens.
For an end-to-end comparison, run the same `--perplexity-file FILE -n 1024`
in fresh processes with and without `--qwen-refit`, omitting `-p`. Lower
perplexity is better. Short prompts may finish before any update is ready.

Run `make VULKAN=1 tests/test_qwen_refit && ./tests/test_qwen_refit` to
exercise both routing layouts, topic changes, publication and read failure
with synthetic weights. Set `DS4_VK_NO_REPACK=1` for the raw IQ2/Q2_K path.

### Joint expert fitting and dynamic precision

For resident IQ2_XXS/Q2_K models, the following experimental modes require
`--qwen-refit` and the matching BF16 file. Leaving `DS4_QWEN_REFIT_MODE`
unset or setting it to `block` keeps the blockwise algorithm above.

```sh
DS4_QWEN_REFIT_MODE=mixed DS4_QWEN_REFIT_SLOTS=8 ./ds4 --backend vulkan \
  -m gguf/Qwen4-35B-A3B-IQ2_XXS-Q2_K-Routed-BF16.gguf \
  --qwen-refit gguf/Qwen4-35B-A3B-BF16.gguf \
  --ctx 8192 --nothink -p 'Explain the convergence of Newton’s method.' -n 512
```

Both modes keep eight FP16 input vectors per routed expert. During prefill
these come from the expert routing list, whose order can vary. The worker
replays the BF16 and quantized gate, up, SwiGLU and down computations. For
six inputs it uses a damped least-squares step to compensate accumulated
error in each successive block. This uses channel correlations through the
empirical Hessian XᵀX, without storing or inverting a full Hessian. The
down projection accounts for changes in the preceding SwiGLU activations.
The usual moving channel energies still cover all hits.

The other two inputs check the total squared expert output error. A
candidate must improve on the resident IQ2 expert. The worker then fits
a rank-two linear correction from the original input to the remaining
output error, retaining it only if the two-input check improves again.
This is a local acceptance test. It cannot predict token accuracy.

- `joint` updates IQ2_XXS/Q2_K weights in place. Evicting a correction
  leaves the accepted low-bit weights in memory.
- `mixed` builds Q4_K gate/up/down weights for hot experts from BF16.
  The ordinary IQ2 pass still runs. Separate Q4_K dispatches replace the
  selected outputs before the weighted reduction. Eviction restores the
  original IQ2 path immediately. This consumes extra bandwidth and memory.

`DS4_QWEN_REFIT_SLOTS` sets the cache size per layer (1–32, default 8).
A new expert must be more than 25% hotter than the coldest cached expert
to displace it. The three CPU workers can queue more fits during prefill
in mixed mode with more than eight slots. No refit writes to disk. The
startup log reports additional buffer sizes separately from the model
memory estimate. Exit counters count promotion and residual events over
the whole process, including entries that were later evicted.

## Vision and SSD expert streaming

Qwen4-35B-A3B loads the vision encoder built into its GGUF at startup; type
`/read image.png` at the prompt. Qwen3.8 needs the matching separate encoder,
passed to the standard executable:

```sh
./download_model.sh qwen38-vision
./ds4 --backend vulkan \
  -m gguf/Qwen3.8-Flash-Next-Q2.gguf \
  --vision gguf/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf \
  --ssd-streaming --ssd-streaming-cache-experts 2GB \
  --ctx 8192 --prefill-chunk 128 --power 90 --nothink
```

Use `/read image.png` in the CLI or normal image content in server requests.
Vision supports the existing resize limits, image-position handling, and image
cache. The encoder adds about 0.57 GiB of weights plus temporary activations.
`DS4_QWEN4_IMAGE_MAX_TOKENS=64` lowers the maximum image token count for small
images/tests; the normal default is 1024. Add `--mtp` for embedded speculation.

With SSD streaming, the Q2 model keeps **6.32 GiB of static weights** resident
instead of 41.72 GiB of all language weights. Routed gate/up/down triplets are
read on demand into an LRU cache, including the MTP layer's Q4_K/MXFP4 experts.
A pool of reader threads loads each wave of missing experts in parallel while
the GPU runs cached experts or the previous wave.
The original GGUF offsets remain the engine interface; static tensors are
packed into a smaller GPU allocation. No full expert mmap is uploaded.

`--ssd-streaming-cache-experts N|NGB` bounds the cache by slots or bytes. Without
an explicit budget, Vulkan starts with an 8 GiB ceiling, capped for the model,
static weights, vision and estimated session buffers. Slots accommodate the
largest expert, including mixed-precision MTP. Unlike the GLM streaming path,
this byte budget does not reserve full prefill layers. Cache buffers allocate
on demand; all sessions share the cache. `--ssd-streaming-cold` skips startup
seeding but retains demand-loaded experts. An explicit
`--ssd-streaming-preload-experts N` seeds expert IDs evenly across layers;
Qwen has no bundled popularity profile. Full-layer retention remains GLM-only.

SSD streaming trades throughput for memory. On the local machine on
2026-11-27, a 47-token prompt with a 2 GiB cache ran at about 4.8 prefill
tokens/s and 2.6 decode tokens/s over 32 generated tokens at `--power 90`
(the earlier single-reader version managed 1.7 and 0.57); workloads and cache
locality change this substantially. Resident inference remains far faster
when it fits.

## Memory on the 64 GB machine

The local Q2 GGUF has 41.72 GiB of resident weights and a 95.37 GiB BF16 n-gram
table. The n-gram table stays on disk. At startup, up to eight readers load
the resident weights directly into coherent device memory in chunks of at
most 8 MiB. With SSD streaming they read only the static tensor spans.
Both paths preserve GGUF byte offsets and release file-cache pages as each
read finishes. On the 64 GB M1 Max with its internal SSD, median time from
CLI launch to backend initialization over three cold-cache runs fell from
24.2 to 9.5 seconds for the resident model and from 6.7 to 1.7 seconds with
a 2 GiB expert cache (`--ctx 256 --prefill-chunk 32`).

Borealis sizes its Vulkan heap from the Aurora kernel's GPU memory admission
limit (`gpu_mem_limit_pct` under `/sys/devices/platform/soc/*.gpu/`), so the
heap matches what the kernel will actually allocate: 53.26 GiB on a 64 GB
machine configured at `85%`. Setting `gpu_mem_limit_pct` below 100 (for
example `85` via udev/tmpfiles) lets Borealis expose that full admission limit
as its `VkMemoryHeap` while leaving RAM for the OS, and adding
`aurora.compute_preempt=1` to the kernel command line enables AGX hardware
compute preemption for desktop responsiveness. At 53.26 GiB, about 11.5 GiB
remains beyond the weights for context, workspaces and allocator overhead. The
8K context / 1024-token chunk configuration plans about 43.2 GiB total. Heap
checks reject allocations that would exceed the heap and report its size.
Setting `HK_SYSMEM` (bytes) overrides the driver's size; do not set it in the
desktop session, because a smaller value only takes memory away from ds4.

The Vulkan default Qwen prefill chunk is 1024. Prefill buffers grow with both
the chunk and the context. `--ctx 102400 --prefill-chunk 8192 --mtp` fits in
the default heap; if a longer context or a larger chunk fails the heap check,
lower the chunk first, since it costs far less than shortening the context.
Serial server sessions can share the existing Qwen transient arena; KV caches
and recurrent state remain session-owned.

## Implementation

- `ds4_vulkan.c` implements `ds4_gpu.h`, the same backend contract used by the
  engine's Metal/CUDA graph scheduling. Vulkan-specific internals stay private.
  `ds4_vulkan.h` keeps scheduling and SSD expert-cache orchestration private to the backend.
- `ds4_vulkan_unavailable.c` provides explicit unsupported-operation boundaries
  for unrelated model/device APIs required by the common engine link.
- `vulkan/*.comp` contains GLSL compute shaders compiled to SPIR-V at build time.
  Buffer device addresses preserve 64-bit model offsets and avoid descriptor
  range limits for the large resident weight allocation. Device initialization
  enables Vulkan 1.3 `maintenance4` alongside `bufferDeviceAddress`, float16,
  and 8/16-bit storage features.
- For resident Q2 weights, load-time in-place MoE repacking converts routed
  `Q2_K` down projections to `Compact224` (dropping unused 640-to-768 padding on
  Qwen3.8 and packing 512-wide Qwen4-35B rows in-place at 168 bytes) and
  `IQ2_XXS` gate/up projections to an aligned split-half layout with zero extra
  RAM. The IQ2 matrix prefill kernel caches 128 complete sign masks including
  parity. Devices with less than 17,920 bytes of workgroup shared memory keep
  the original IQ2 layout. Both decode kernels support 4x-split BF16 shared experts with multi-token
  weight reuse for MTP verify, and short prompts use small-batch grouped MoE
  kernels when average tokens per expert are low. `tests/test_vulkan_moe_repack`
  checks repacked decode, small-batch prefill, and coopmat prefill outputs
  against the raw kernels. Aligned BF16 projections with 9–64 tokens and at
  most 640 output rows use 16×16 tiles with 16-byte weight loads.
- Host-visible coherent slabs hold weights, activations, KV and recurrent state.
  Tensor views share allocation ownership. Freeing an owner waits for pending
  work; unused slabs are reclaimed when growing workspaces.
- Commands are batched between the engine's begin/end calls, with barriers
  between dependent operations. Host reads/writes and snapshots synchronize
  pending work. At full power, flush submits asynchronously using four command
  buffers. A barrier makes writes visible to later batches. Throttling and
  timestamp profiling wait for each submission. A pool of reader threads
  overlaps SSD expert reads with GPU work.
- Grouped expert prefill uses 32-token cooperative-matrix tiles when the GPU
  supports them. The fallback uses eight-token tiles. Resident and SSD-streamed
  experts use the same arithmetic. The resident path compacts tiles on the GPU
  and launches one indirect dispatch per projection without reading counts back.
  Expert pipelines specialize the weight format and gate/up versus down
  operation so unused dequantizers and accumulators are eliminated.
- The 128-wide GDN state scan uses 32-lane subgroups and keeps state in registers
  across tokens. Its reduction preserves the original workgroup arithmetic,
  including both speculative snapshots. Other shapes use the generic kernel.
- Qwen text GPU coverage includes dense projections (F32, F16, BF16, Q8_0,
  Q4_0, Q4_K), IQ2_XXS/Q2_K/Q8/Q4_K/MXFP4/BF16 routed and shared expert
  projections (grouped and direct), 256- and 512-expert router/reduction,
  F16/BF16/Q8/F32 hyper-connections (including `E=2048, rank=256` and
  `E=2560, rank=320`), GDN (`Hv=32` and `Hv=48`), attention and its indexer,
  BF16/F32 PLE, MTP, argmax and directional steering.
- Cooperative-matrix prefill attention (`qwen_attn_mm.comp`) normalizes queries
  per head and splits query/probability operands into hi+lo FP16 pairs so
  `Q*K^T` and `P*V` retain FP32 accuracy (`< 1e-5` against the FP64 reference)
  across extreme query scales and long contexts without FP16 underflow or drift.
- Multi-shard BF16 Qwen4-35B-A3B splits (`00001-of-00003.gguf`) load resident
  weights from the contiguous mmap; SSD expert streaming (`--ssd-streaming`)
  supports single-file IQ2_XXS/Q2_K, Q4_K, MXFP4, Q8_0 and BF16 GGUFs.
- On devices with less than 32 KiB of compute shared memory, `vk_smem_ok()`
  gates high-occupancy cooperative-matrix shaders cleanly against
  `maxComputeSharedMemorySize` (overridable for testing via `DS4_VK_MAX_SMEM`).
- Grouped expert operands and half KV writes use explicit ties-to-even rounding
  to avoid driver-dependent float-to-half conversion differences. Q2 down rows
  retain their padded physical stride but only read logical activation columns.
- The fast Q8 GEMV requires 32-lane arithmetic subgroups. Other subgroup sizes
  use the generic reduction shader. Large IQ2 lookup tables live in device
  buffers rather than shader constant arrays.

Other expert quantizations retain reference implementations and are not claimed
as GPU-accelerated release targets. Missing shaders for supported GPU operations
cause failure rather than silently falling back to CPU execution.

## Validation

Validated on the target 64 GB M1 Max running Linux/Borealis: the full Qwen
kernel suite (including cache-only attention prep and MTP projection), runtime
ordering/lifetime checks, SSD streaming and MoE repacking tests, resident versus
SSD parity, exact disk-checkpoint continuation and fresh-prefill replay through
8192 tokens, n-gram read failure/recovery, session snapshots/rewinds, MTP and
directional steering, vision parity against Hugging Face, and live server/agent
regressions (including `--power 90`). CPU compile paths were checked; CUDA and
ROCm hardware runs were unavailable locally.

```sh
make -j4 VULKAN=1 test
# Focused Q2 and Qwen4-35B-A3B kernel subsets:
DS4_TEST_QWEN4_ONLY=q2 make test-qwen4-vulkan
DS4_TEST_QWEN4_ONLY=qwen35b make test-qwen4-vulkan
# Production-shape Qwen4-35B-A3B MoE oracle (Q4-35B and BF16-35B):
make VULKAN=1 test-qwen4-vulkan-production

make -j4 VULKAN=1 tests/test_qwen4_ngram_state tests/test_qwen4_prefill
./tests/test_qwen4_ngram_state gguf/Qwen3.8-Flash-Next-Q2.gguf
DS4_TEST_QWEN4_CHECKPOINT_SWEEP=1 ./tests/test_qwen4_prefill \
  gguf/Qwen3.8-Flash-Next-Q2.gguf speed-bench/promessi_sposi.txt 8192
```

The kernel harness compares release and small shapes against independent CPU
references, including padded Q2 rows, grouped half operands, tensor guards,
attention selection and recurrent snapshots. The runtime test covers batched
ordering, host synchronization, freed views/owners, failed model uploads and
cleanup/reinitialization. Model tests cover disk-read failure/recovery, exact
session replay, MTP, snapshots, shared arenas and the sparse attention boundary.
Omit `DS4_TEST_QWEN4_CHECKPOINT_SWEEP` for the slower exhaustive fresh-prefill
replay sweep. Run large model tests sequentially to avoid loading multiple copies.

Measured device: Apple M1 Max G13C, Mesa 26.3.0-devel Borealis, Vulkan 1.4.363,
32-lane subgroups, 32 KiB shared memory and 256-byte push constants.
The backend uses cooperative-matrix shaders for supported dense, attention and
expert prefill operations when the driver exposes the matching tile formats.

For kernel attribution, `DS4_VK_PROFILE=1` reports accumulated Vulkan timestamp
intervals per pipeline, submission count and wall time waiting for fences at
shutdown. Timestamp collection changes GPU scheduling and adds overhead; use
uninstrumented `ds4-bench` runs for throughput comparisons. Pipeline intervals
exclude some driver, synchronization and host costs and must not be treated as
an end-to-end time breakdown. `DS4_VK_GDN_REFERENCE=1` selects the original GDN
scan for diagnostic comparisons; the focused GDN tests compare both scans'
outputs, final states and speculative snapshots byte for byte.

A few overrides exist for A/B experiments, not for normal use:
`DS4_VK_NO_COOP_MAT=1` disables the cooperative-matrix shaders,
`DS4_VK_NO_REPACK=1` disables load-time in-place MoE repacking,
`DS4_VK_NO_Q2K_128T=1` disables the 128-thread `Q2_K` down prefill kernel,
`DS4_QWEN4_DECODE_FUSIONS=0` disables fused decode kernels,
`DS4_QWEN4_NO_ATTN_MM=1` disables the cooperative-matrix prefill attention,
`DS4_QWEN4_DENSE_MM_EXACT_FP32=1` forces FP32 dense prefill GEMM instead of
FP16 cooperative matrices for BF16/F16 dense projections,
`DS4_VK_MAX_SMEM` overrides the reported shared-memory limit for shader gating,
`DS4_QWEN4_ATTN_NSG` and `DS4_QWEN4_ATTN_SPLIT_KEYS` change the decode
attention layout (defaults 6 subgroups and 64 keys per split), and
`DS4_QWEN4_FLUSH_LAYER` picks the trunk layer after which decode submits the
work encoded so far (`0` keeps one submission per token).

## Resident Q2 performance on the M1 Max

On November 27, 2026, the standard `ds4-bench` processed 8,192 prompt tokens
at about 363 tokens/s and 128 teacher-forced decode tokens at about 31.7
tokens/s; at 2,048 tokens the rates were about 379 and 32.0 tokens/s. Each
figure is the mean of four runs that agreed within 1%, with Mesa 26.3.0-devel
Borealis on a 64 GB M1 Max running `7.3.0-ds4-ARCH`, `--power 100` and the
backend's default driver selection. The macOS Metal profiles
taken on the same machine on November 24 measured about 269 prefill and 26.6
decode tokens/s at 8K. In the resident versus SSD regression, prefill logits
match exactly; later decode logits stay within 0.0015, with identical greedy
choices and exact checkpoint continuation.

```sh
./ds4-bench -m gguf/Qwen3.8-Flash-Next-Q2.gguf \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-start 8192 --ctx-max 8192 \
  --ctx-alloc 8321 --prefill-chunk 1024 --gen-tokens 128 --teacher-forced-decode
```

## Earlier measurements

The first Borealis measurement, on November 25, was 219 prefill and 25.7
decode tokens/s at 8K.

The first optimization pass on 2026-10-23 (GPU expert compaction, expert
pipeline specialization and the subgroup GDN scan, prior to cooperative-matrix
kernels) raised 1024-token prefill from 11.4 to 13.2 tokens/s and decode from
4.9 to 5.4 tokens/s, with bit-identical frontier logits.

## Vision and SSD regression tests

```sh
make -j4 VULKAN=1 tests/test_vulkan_streaming tests/test_qwen4_vulkan_ssd tests/test_qwen4_vision
./tests/test_vulkan_streaming
./tests/test_qwen4_vulkan_ssd gguf/Qwen3.8-Flash-Next-Q2.gguf
python3 tests/test_vulkan_vision.py gguf/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
python3 tests/test_qwen4_vulkan_server.py gguf/Qwen3.8-Flash-Next-Q2.gguf \
  gguf/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

The vision comparison needs PyTorch, Transformers with `qwen4_exp`, NumPy,
Pillow and `gguf`; it loads the same quantized GGUF weights into HF, avoiding
confounding quantization error with backend differences. The SSD unit test
covers one-slot eviction, cache hits, cold starts and failed-read recovery.
The model comparison checks logits and exact checkpoint continuation. The
server regression covers image changes, SSE responses, MTP, concurrent requests
and disk KV reuse after restart. These GPU tests use a 90% duty target.
