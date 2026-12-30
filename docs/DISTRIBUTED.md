# Inference Across Machines

[README](../README.md)

There are two modes:

| Mode | Split | Main use |
| --- | --- | --- |
| Tensor parallelism | Routed experts and per-layer work across two Macs or two Sparks | Resident inference with lower per-token work on each GPU |
| Pipeline parallelism | Complete layer ranges across several machines | Fit larger models and overlap long prefills |

These are separate from [tensor parallelism across CUDA cards](CUDA_MULTI_GPU.md).
Network protocols have no authentication or encryption. Use trusted machines
and a trusted network; run the same commit on every peer. Model paths and
artifacts must agree. Update all TP peers together when changing versions.

## Tensor parallelism between two Macs

This is a 50/50 split with exactly one worker. Do not pass `--layers`.
Routed experts are sharded; attention partitioning depends on the model. Both
GPUs work on the same token and exchange partial results. This can reduce generation
latency, but the gain depends on the model, link, and comparison setup.

Two 128 GB Macs are useful for V4 Flash Q4/MXFP4 or GLM 5.3 Flash Q4.
GLM 5.2 IQ2_XXS is another tested capacity setup. V4.1 Flash Q2 also runs
on two 128 GB Macs. Download `ds41f-tq2` on each and pass the same `-m` path
on both. The 1214 file and memory budget are described [below](#deepseek-v41-flash-1214).
A larger quant may need larger machines even though its tensor layout is supported.

### Link setup

Use a Thunderbolt cable. RDMA requires an active verbs device with an
IPv4-mapped GID; a working ping alone does not establish that.

```sh
rdma_ctl status
ibv_devinfo -v
```

Addresses must be on the cabled member interfaces, not only the Thunderbolt
bridge. For example, after checking which interfaces are active:

```sh
# Machine A, example member interface en1.
sudo ifconfig en1 inet 10.99.0.2/30 alias
# Machine B, example member interface en6.
sudo ifconfig en6 inet 10.99.0.1/30 alias
```

For the large tested shards on otherwise idle 128 GB Macs, the setup raised
the per-boot GPU wired-memory limit on both machines:

```sh
sudo sysctl iogpu.wired_limit_mb=120000
```

This is specific to that memory configuration. It grants a larger GPU budget;
it does not create more RAM. Check model, context, and system headroom before
raising a limit on your machine.

### Start the pair

Download the same model on both machines. For GLM 5.3 Flash Q4:

```sh
./download_model.sh glm53-q4
```

Start the worker first; it retries while the coordinator loads:

```sh
# Machine B.
./ds4 --tensor-parallel --role worker \
  --coordinator 10.99.0.2 9911 --transport rdma --ctx 8192

# Machine A.
./ds4 --tensor-parallel --role coordinator \
  --listen 10.99.0.2 9911 --transport rdma --ctx 8192
```

The verbs device and GID are selected automatically. If ambiguous, specify
`--rdma-device` and `--rdma-gid-index` from `ibv_devinfo`. Use `--transport tcp`
on both peers when RDMA is unavailable. Do not probe the waiting coordinator
with `curl` or `nc`: it may treat the connection as a worker handshake.

Keep workers running in a terminal or managed session and retain both logs.
Do not treat repeated handshake or RDMA timeouts as successful QA merely
because a retry works.

The coordinator can be `ds4`, `ds4-agent`, `ds4-server`, or `ds4-bench`;
workers run `ds4`. For models with vision support, pass the same `--vision FILE`
to both for image input. Use the same build on both machines. Starting
with protocol version 22, V4.1 sends only the positions and identities of
images already in the live prefix. Both ranks verify that prefix before
using it.
For GLM MTP, enable `--mtp` on both. For DeepSeek DSpark, both need the
matching support model and DSpark options. This includes V4.1.

TP disk-cache restore currently rebuilds the exact saved token prefix on both
ranks rather than restoring the coordinator alone. Expect prefill on restore.
See [speculation](SPECULATIVE_DECODING.md) and [serving](SERVER.md).

## Tensor parallelism between two Sparks

V4 Flash 0731 Q2/MXFP4 and V4.1 Flash Q2 text inference support one GPU per rank,
with a 50/50 expert split. Each Spark holds about 45 GiB of Flash 0731 Q2
weights, 77 GiB of Flash MXFP4, or 81 GiB for V4.1, plus context and runtime
buffers. V4.1 Engram tables stay on disk. Do not add `--ssd-streaming` or
`--cuda-tensor-parallel`: those select different memory/execution modes.

Build the same commit with `make cuda-spark` on both machines and download
`ds41f-q2` on both. RDMA needs the libibverbs development headers at build time,
its runtime library, and an active RoCEv2 link. Check `ibv_devinfo -v` and use
the addresses of the directly connected ports, not the management network.

For example, with the coordinator at `172.31.250.1` on the direct link:

```sh
# Worker.
./ds4 --cuda -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf --ctx 32768 \
  --tensor-parallel --role worker --coordinator 172.31.250.1 9911 \
  --transport rdma

# Coordinator.
./ds4 --cuda -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf --ctx 32768 \
  --tensor-parallel --role coordinator --listen 172.31.250.1 9911 \
  --transport rdma
```

The link address selects the matching verbs device and GID. If selection is
ambiguous, use `--rdma-device` and `--rdma-gid-index`. TCP is also available
with `--transport tcp` on both peers.

For Flash 0731, download `ds4f-q2` or `ds4f-mxfp4` on both hosts and use its
GGUF path in the same commands. For DSpark, download `ds4f-dspark` on both and
add `--dspark --mtp-model PATH` to both commands. With MXFP4 over RDMA, both
GPUs also share the drafter work. This needs about 2.5 GiB extra per rank,
beside the support model and context. If the worker has no drafter, or the
configuration cannot use the split, drafting stays on the coordinator.
Speed depends on the prompt.

The coordinator can be `ds4-agent`, `ds4-server` or `ds4-bench`. Match context
sizes and any `--prefill-chunk` overrides on both sides. For V4.1, five or more
ready sessions use native batched decode; smaller groups run in order.
Use `--batched-session 8` on the server and allow memory for all eight contexts.
Flash 0731 network sessions currently run in order, without native batching.
The DeepSeek CUDA network TP configurations above are text-only.

### Mistral 5 Flash Q8_0 + Q2_K on two Sparks

Use one GB10 per rank, the same GGUF on each host and the same build
on both. CUDA network TP requires leaving `--quality` off. These commands
run the model with resident weights. The coordinator maps about 79 GiB
of weights and the worker about 77 GiB. Allow additional memory for the
vision encoder, context, projection caches and registered transfer buffers.

```sh
# On both hosts, set the path and the coordinator's direct-link address.
model=gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf
leader=172.31.250.1

# Coordinator
./ds4-server --cuda -m "$model" --ctx 16384 --prefill-chunk 8192 \
  --tensor-parallel --role coordinator --listen "$leader" 9911 \
  --transport rdma --mtp --mtp-draft 15 --port 8000

# Worker
./ds4 --cuda -m "$model" --ctx 16384 --prefill-chunk 8192 \
  --tensor-parallel --role worker --coordinator "$leader" 9911 --transport rdma
```

The coordinator listens on loopback by default. Keep the context and
prefill settings in sync. The 16,384-token context includes the prompt,
cached history and generated response. Check the startup logs for
`20/40 heads per layer`, `188 decode gates` and `tiled Q2_K experts`.
The prompt window requires registered buffers and tiled expert dispatch
on both ranks. Check for `prefill_cap=8192` after the handshake. Use a
smaller chunk on both hosts if memory is tight.

With two direct RoCE links on Linux, pass both local device names in
matching link order, for example `--rdma-device mlx5_0,mlx5_1` on each
host. Check the RoCE v2 GIDs and connectivity on each link first. A
single `--rdma-gid-index` must work on both local ports. Both ranks must
agree on the device count. With the RDMA command mailbox active, large
prompt and verification transfers can use both links. The receiver waits
for both completions. A single device still works. For TCP, change the
transport on both hosts and omit the verbs options.

#### Prefill and prompt reuse

The two ranks split GDP heads, attention queries and FFN work. During
prefill, full 512-token tiles retain the reduction order of an individual
512-token chunk. A final partial tile runs separately. The experts can
reuse their weights across the larger batch. Both ranks exchange the
Q8_1 blocks used by the next Q8_0 projection when the shape allows it.
This transfers 36 bytes per 32 values in place of 128 bytes of FP32.

The tiled Q2_K path rearranges each rank's private weights at startup.
For uneven routing, a rank can send work for up to two busy experts to
its peer. Each result goes back to its original top-k position before
the contributions are added. Sparse kernels skip exact zeros and fall
back to the regular kernel if the compact representation does not fit.
The GGUF on disk is unchanged.

A live text session can retain up to 32 checkpoints, including up to
four chunk boundaries. For example, an 8,192-token chunk can keep 15
interior checkpoints spaced 512 tokens apart. After an edit, both ranks
restore a matching boundary compatible with the new reduction schedule.
The coordinator recomputes logits from the saved residual when needed.
A full retry can also use the previous answer as proposals, subject to
target verification.

A sharded GDP checkpoint on disk stores the token history. Restoring it
replays the tokens on both nodes. Use separate disk cache directories
for TP and single-GPU runs.

#### Optional MTP acceleration

`--mtp-draft 15` allows up to 15 proposals after the first token. The
predictor can copy a matching suffix from the session or shorten an
uncertain draft. The target model verifies proposals. The two ranks
restore GDP state, convolution history and KV rows for the accepted
prefix. Only committed tokens advance the request's random generator.

To accelerate proposals, install NumPy and run these commands on the
coordinator **before** starting the server. The optional PCA file is
about 131 MiB. Regenerate it for each GGUF.

```sh
python3 gguf-tools/mistral5_draft_pca.py "$model" gguf/flash-q8-draft.pca
export DS4_M5_DRAFT_PCA="$PWD/gguf/flash-q8-draft.pca"
```

Check the log for `PCA-256`. A missing or incompatible file falls back
to the full draft head. The shortlist changes proposals only. The target
still scores the full vocabulary. For acceptance statistics at session
close use `--mtp-timing` in place of `--mtp`. Omit the MTP options for
ordinary decoding.

At temperature 1 with top-k disabled, top-p 1 and `0.02 <= min_p < 1`,
the RDMA mailbox can exchange only candidates within four logit units
of each local maximum. The coordinator restores token ID order before
sampling. Overflow and nonfinite scores trigger a full exchange. With
PCA and enough scratch space, a spare row can verify an alternative
proposal from the same prefix. The target samples once at that position.
The Mistral 5 default `min_p=0.005` uses the full exchange and skips the
alternative row. PCA can still accelerate proposals.

See the [GB10 benchmark](../speed-bench/mistral5_gb10.md) for timings,
response checks and the difference between the two sampling cutoffs.

#### Which weights can use these paths?

The resident CUDA split depends on tensor shapes. Mistral 5 Nano can
divide its 24 GDP heads and split the shared FFN and vocabulary. The
wider verification window and dual-link transfers require Flash on
two GB10 GPUs. SSD streaming skips the resident split.

The 8,192-token window also requires 512 experts with 10 selected per
token, 5,632 hidden units and Q2_K up and down expert matrices of
1,536 × 7,168 and 7,168 × 1,536 throughout the routed layers. Mixed
IQ2_XXS/Q2_K, TQ2 and MXFP4 Flash weights use the regular expert path.
A Q2_K tensor in a different model family does not enable these kernels.

### Mistral 5 Flash MXFP4 on two Sparks

The 422B MXFP4 model needs about 120 GiB of weights per rank before
the image encoder and runtime buffers. Use SSD streaming on both nodes.
Each rank reads only its half of the routed experts and caches them on
its own GPU. Both nodes need the complete GGUF on local SSD and the same
build. The options below give each rank a 61.36 GiB expert cache.

```sh
# On both machines, set the path and the coordinator's direct-link address.
model=gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf
leader=172.31.250.1

# Worker
./ds4 --cuda -m "$model" --ctx 8192 --prefill-chunk 512 \
  --tensor-parallel --role worker --coordinator "$leader" 9911 \
  --transport rdma --ssd-streaming --ssd-streaming-cache-experts 5632

# Coordinator
./ds4-server --cuda -m "$model" --ctx 8192 --prefill-chunk 512 \
  --tensor-parallel --role coordinator --listen "$leader" 9911 \
  --transport rdma --ssd-streaming --ssd-streaming-cache-experts 5632
```

Check both logs for `50/50 expert ownership, rdma transport`. The HTTP
server listens on loopback by default. CUDA network TP with SSD streaming
is specific to Mistral 5 and requires leaving `--quality` off.

## DeepSeek V4.1 Flash 1214

On two Sparks, download `ds41f-q2` on each machine and use the
[DeepSeek TP commands](#tensor-parallelism-between-two-sparks) with
the coordinator's direct-link address. On two Macs,
download `ds41f-tq2` on each, replace `--cuda` with `--metal` and use
`-m gguf/DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf` on both sides.

Either file takes 341 GiB on each disk. Each GPU keeps 80.56 GiB of weights
resident, including its half of the routed experts. Allow about 8 GiB more
per GPU at 32K context. The two Engram tables account for another 189 GiB
in the file. DwarfStar reads just the rows it needs from disk. Leave
`--ssd-streaming` off.

With the original IQ2 file, a 1024-token story prompt and 192 greedy tokens we measured
52 tokens/s on two M5 Max Macs over Thunderbolt RDMA and 24 tokens/s on
two DGX Sparks over RoCE. With the V4.1 DSpark file we got 46 and 22
tokens/s on the same prompt. Try ordinary decoding first. If you have the
[matching drafter](SPECULATIVE_DECODING.md), pass `--dspark --mtp-model FILE`
to both processes to try it on your own prompts.

## Pipeline parallelism

Each process maps only its assigned layers, retaining that slice of the KV
state. Layer ranges are inclusive. `N:output` includes the final layer and
output head. Activations travel from one stage to the next over TCP.

For Flash Q4 on two machines, download `ds4f-q4` on both, then start each side.
Replace the example address with your coordinator's reachable address:

```sh
# Machine A.
./ds4 --role coordinator --layers 0:19 --listen 10.99.0.2 9911

# Machine B.
./ds4 --role worker --layers 20:output --coordinator 10.99.0.2 9911
```

Normally give the output head to the final worker. With several workers,
choose non-overlapping ranges covering the entire model. Workers register
their ranges with the coordinator; intermediate workers forward activations
directly to the next stage.

Long prefill chunks can occupy different stages simultaneously. A single
generation stream cannot use that overlap: each token must finish the route
before the next one is sampled. Use pipeline mode primarily for capacity and
long-prefill throughput, not as a guaranteed decode speedup.

### Tuning and recovery

Keep default chunk sizes first. `--dist-prefill-window N` controls the number
of chunks in flight; `--dist-prefill-chunk N` overrides the session-derived
chunk size. `--debug` shows route and per-hop timings.

Activations use 32-bit transport by default. `--dist-activation-bits 16` halves
the payload; `8` is more aggressive. These change numerical precision on the
wire, not weights or KV storage. Validate output when changing them.

A disconnected worker invalidates the route. In-flight work can fail; later
requests need a complete route before proceeding, and the coordinator can
replay the saved token prefix to rebuild worker state. Pipeline snapshots
serialize all layer slices into one payload and redistribute them when loaded.

For protocol details, see [ds4_distributed.c](../ds4_distributed.c)
and [ds4_tp.c](../ds4_tp.c).
