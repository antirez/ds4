# Mistral 5 Flash on two GB10 GPUs

Two DGX Sparks ran CUDA 13.0 tensor parallelism on Linux with the same
NemoChonk Flash 422B A24B Preview Q8_0 + Q2_K GGUF and a 16,384-token context.
The reference is [upstream c9f4f1e](https://github.com/antirez/ds4/commit/c9f4f1ed436bca455439dc8662e1c5e790bb0251).
Both builds used the same per-host drivers (595.112.07 on the coordinator and
580.196.07 on the worker). Each run used a single client and an already
loaded model. Both copies of the GGUF had SHA-256
`83381daff64de58265787abe2f41cb5ce6aac0e5bd5daba342931fcb008ea470`.

## Matched comparison

The unmodified reference fails on RDMA at the first decode step with
`gate order broke: layer 5 gate 0 vs seq 1` in both `ds4-bench` and
`ds4-server`. Its first routed exchange is at layer 5. The receiver
expected layer 0. Both builds completed over TCP, so the comparison
uses TCP on the same direct link and 512-token chunks on both builds.

`ds4-bench` uses greedy decoding without MTP. Each row processes 2,048
new prompt tokens and generates 128. Rates are tokens/s in one sweep.

| Context | Prefill, upstream | Prefill, PR | Decode, upstream | Decode, PR |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 65.21 | 661.08 | 8.80 | 12.06 |
| 4,096 | 63.58 | 649.44 | 8.74 | 12.18 |

[Upstream CSV](gb10_flash_tcp_main.csv) · [PR CSV](gb10_flash_tcp.csv)

The full 262,144-entry logit dumps matched byte for byte at both
frontiers. All 256 per-step decode hashes also matched. Both runs had
`DS4_BENCH_DECODE_LOGITS_HASH` enabled.

**Numerical scope.** The PR preserves the original 512-row reduction
order when batching larger prompts. Upstream with a 2,048-token chunk
gave different logits at the first frontier on both TCP and RDMA. The
two transports agreed with each other. The top token was the same.
The PR's RDMA run with 2,048-token chunks matched the 512-token reference
at both frontiers. Exact parity here is relative to that reference.

### Follow-up on the next upstream commit

[Upstream 18495dc](https://github.com/antirez/ds4/commit/18495dccf94a1f15c5e3442437dcfc01f1649859)
changed image preprocessing during the test window. We repeated the
2,048-token TCP comparison after integrating that commit, with the
same settings and `--ctx-max 2048`. The [single-run CSV](gb10_flash_tcp_update.csv)
shows prefill moving from 64.89 to 655.49 tokens/s and greedy decode
from 8.64 to 12.11 tokens/s. The full logit dump and all 128 step
hashes matched both the updated base and the previous 512-token
reference. The HTTP comparison below uses the original `c9f4f1e` base.

## Streaming API

Server medians in tokens/s over TCP with 512-token chunks. The run
count is per build. A count of one denotes a single observation.

| Test | Runs | Upstream | PR | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 2,048 input tokens | 1 | 64.03 | 647.39 | 10.11× |
| 4,132 input tokens | 2 | 63.32 | 626.78 | 9.90× |
| 8,223 input tokens | 1 | 62.80 | 631.52 | 10.06× |
| Chat, default `min_p=0.005`, 512 output tokens | 3 | 9.03 | 20.78 | 2.30× |
| Chat, `min_p=0.05`, 512 output tokens | 2 | 9.03 | 20.00 | 2.22× |
| Story, `min_p=0.05`, 887 output tokens | 1 | 9.12 | 38.12 | 4.18× |

[Per-request results, timings and digests for TCP and RDMA](gb10_flash_server.csv)

The prefill rows measure the entire uncached prompt, including any
partial chunk. Each checks 16 greedy output tokens. Generation rates
include reasoning and exclude prefill. The 512-token chat stops inside
a leading `[THINK]` block. The 887-token story ends normally. Draft
acceptance, and therefore throughput, depends on the text and sampler.

A low-priority build overlapped some of the streaming trials. No second
model instance was running on either GPU.

The servers used `--mtp-timing --mtp-draft 15`. For Flash TP, upstream
uses single-token decode. The PR used a PCA-256 proposal head built
from the same GGUF. Each comparison kept the request, seed (1432),
sampling settings, finish reason, token counts and response digest fixed.

## RDMA on the PR

Server medians in tokens/s from three runs per cell. The configurations
differ in both link count and prefill chunk size. The table measures
their combined effect on this build.

| Test | One link, 2,048 | Two links, 8,192 |
| --- | ---: | ---: |
| 2,048 input tokens | 883.58 | 882.53 |
| 4,132 input tokens | 848.03 | 878.39 |
| 8,223 input tokens | 846.37 | 902.72 |
| Chat, default `min_p=0.005`, 512 output tokens | 31.83 | 32.17 |
| Chat, `min_p=0.05`, 512 output tokens | 33.05 | 33.39 |
| Story, `min_p=0.05`, 887 output tokens | 58.84 | 59.63 |

In a separate edit test the server reused 8,192 of 8,228 tokens.
The first streamed fragment arrived in 0.24 s with reuse and 9.21 s
on a cold replay of the same prompt. Both replies had the same digest.

The [one-link CLI sweep](gb10_flash_rdma.csv) used 2,048-token chunks,
greedy decode and no per-step hash logging. It is a separate measurement.
There is no upstream RDMA generation rate for this setup.

## Reproduce

Build the same revision on each host with `make cuda-spark`. Set `model`
and `leader` on both hosts as in the
[two-Spark setup](../docs/DISTRIBUTED.md#mistral-5-flash-q8_0--q2_k-on-two-sparks).
Use a fresh output directory for each run. Run from the repository root.

```sh
# Coordinator
mkdir -p /tmp/flash-bench
DS4_BENCH_DECODE_LOGITS_HASH=1 ./ds4-bench --cuda -m "$model" \
  --tensor-parallel --role coordinator --listen "$leader" 9911 --transport tcp \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-alloc 16384 \
  --prefill-chunk 512 --ctx-start 2048 --ctx-max 4096 --step-incr 2048 \
  --gen-tokens 128 --dump-frontier-logits-dir /tmp/flash-bench \
  --csv /tmp/flash-bench/results.csv 2>/tmp/flash-bench/leader.log

# Worker in a second terminal
./ds4 --cuda -m "$model" --ctx 16384 --prefill-chunk 512 \
  --tensor-parallel --role worker --coordinator "$leader" 9911 --transport tcp
```

For the HTTP runs, stop the CLI pair and start the server and worker
with the same transport and chunk size as the corresponding table.
On the PR, export `DS4_M5_DRAFT_PCA` on the coordinator before startup.
Use `--unit` with your local systemd user unit to read server averages
or omit it to measure client latency only. Set `--url` for a different
server address. The following example uses a unit called `ds4-q2k`.

```sh
python3 speed-bench/mistral5_gb10.py --unit ds4-q2k --prefill 4132 --runs 3
python3 speed-bench/mistral5_gb10.py --unit ds4-q2k --prefill 8223 --check-reuse
python3 speed-bench/mistral5_gb10.py --unit ds4-q2k --chat default --runs 3
python3 speed-bench/mistral5_gb10.py --unit ds4-q2k --chat --runs 3
python3 speed-bench/mistral5_gb10.py --unit ds4-q2k --runs 3 --output /tmp/ds4-stories
```

`--chat default` omits `min_p` to test the current Flash default of 0.005.
The other fixtures pin 0.05, the cutoff used to record the original
digests. The bundled chat uses a client alias for the local Mistral
server and advertises two tools. The client never invokes them. It
hashes reasoning, a NUL and content, plus a second NUL and the JSON
tool deltas for chat. It reports client time to first streamed text
or reasoning (`ttft`), first content, first answer after a leading
thinking block and total elapsed time. `--output` saves counts, timings
and hashes without storing the answer.

Additional checks for the same GGUF and sampler are available with
`--chat full` (1,911 tokens) and `--chat session` (three Italian turns,
12,269 generated tokens). The session test verifies live cache hits of
0, 2,076 and 7,088 tokens. With `--check-reuse` it also replays the
last request from text and checks the separate 7,150-token prompt
reference. Text re-encoding can differ from live sampled token IDs.

## Regression checks on Linux

Run the following checks after the distributed benchmark has stopped.
The synthetic Mistral 5 suite uses NumPy and tests CPU, CUDA, SSD
streaming, snapshots and tensor parallelism. The TP link test also
ran on the physical pair with one and two RDMA devices. The cases
included mismatched links and invalid message ordering.

```sh
make -j2 CUDA_ARCH=sm_121 ds4_test ds4_agent_test tests/test_cuda_tp \
  tests/test_session_state_gpu tests/test_tp_link tests/test_image_decode
./ds4_test --server
./ds4_agent_test
make test-session-state
./tests/test_session_state_gpu
./tests/test_cuda_tp
./tests/test_image_decode
make CUDA_ARCH=sm_121 cuda-regression
make -C gguf-tools quants-shared
DS4_TEST_CUDA=1 python3 tests/test_mistral5_parity.py
python3 tests/test_mistral5_gb10.py
```

These measurements cover the Q8_0 + Q2_K Flash GGUF only.
Other Mistral 5 weight layouts were checked for eligibility using
GGUF metadata. Metal was unavailable on the Linux hosts.
