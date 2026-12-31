# Serving Models

[README](../README.md) | [Client setup](CLIENTS.md)

## Start locally

```sh
./ds4-server --ctx 32768
```

The default address is `http://127.0.0.1:8000`. Use `--host 0.0.0.0` to listen
on other interfaces. Restrict access to trusted clients; for an Internet-facing
deployment, put authentication and TLS in front of the server.

`--cors` enables browser cross-origin headers. It does not change the listening
address or provide access control.

The selected build chooses the backend. Pass `-m FILE` for an explicit model.
Use `--chdir /path/to/ds4` when starting outside the project directory so
relative runtime files such as Metal kernels can be found.

## On-demand loading and idle unloading

To keep the HTTP server available while releasing model memory between uses,
start it with an idle timeout in seconds. For example, to unload after ten
minutes of inactivity, run

```sh
./ds4-server --lazy-load --keep-alive 600 --ctx 32768
```

| Options | Startup | After the last inference request |
| --- | --- | --- |
| Neither | Load immediately | Stay loaded |
| `--lazy-load` | Read GGUF metadata only | Unload after 300 seconds |
| `--lazy-load --keep-alive N` | Read GGUF metadata only | Unload after N seconds |
| `--keep-alive N` | Load immediately | Unload after N seconds, including initial idle time |

Use `0` for immediate unloading. The next inference POST loads the engine
and all session slots before tokenizing the request. Allow extra time for
that first response. Concurrent requests share the load. Model listing,
individual model queries and OPTIONS requests neither load weights nor reset
the countdown. A queued request or an active stream keeps the model resident.
Model queries and shutdown wait for a load or unload in progress. Loading a
large model that is not in the OS file cache can take more than a minute, so
allow for it in health checks and stop timeouts.

Unloading frees the engine, sessions and image cache and releases the ds4
instance lock. If another process has acquired the lock, inference returns
HTTP 503. Retry when that process releases it. A model that cannot be loaded,
such as a missing or damaged file, also returns 503: the server keeps running,
logs the reason and tries again on the next request. With `--kv-disk-dir`, the
server saves eligible prefixes before unloading. Resend the full conversation
to allow reuse, since live-only state is lost. See [disk KV cache](#disk-kv-cache).

Both options support single-host operation, including `--batched-session`.
Multi-host pipeline and tensor-parallel peers require a persistent connection.

## APIs

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | Loaded model information |
| `POST /v1/chat/completions` | OpenAI-style chat |
| `POST /v1/responses` | Responses-style requests and continuations |
| `POST /v1/completions` | Text completions |
| `POST /v1/messages` | Anthropic-style messages |

The Flash and PRO names accepted by the model endpoints are compatibility
aliases, not separate loaded models. The GGUF passed at startup selects the model.

`GET /v1/models` and `GET /v1/models/{id}` include `architecture.input_modalities` and `architecture.output_modalities`. Input modalities are `["text", "image"]` when the loaded engine has vision enabled, otherwise `["text"]`; output modalities are always `["text"]`. Compatibility aliases report the same loaded-engine capabilities.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Explain Redis streams."}],"stream":true}'
```

Chat, Responses, and Anthropic support tools and SSE streaming. Reasoning is
returned separately from visible text in each API's native form. Standard
sampling and output-budget fields are supported; explicit request parameters
take precedence over defaults.

With DeepSeek, `/v1/responses` streams function arguments as the model
writes them. A client can show a long file write immediately by appending
each `response.function_call_arguments.delta` to the item with the matching
`output_index`. Wait for a completed `response.output_item.done` before
running the tool. A truncated call can have deltas and never finish.
The server also sends an SSE comment every five seconds during quiet
stretches of generation, for instance when reasoning is hidden.

DeepSeek and Mistral 5 default to temperature 1 and top-p 1. The default
`min_p` is 0.05 for DeepSeek and 0.005 for Mistral 5.
For DeepSeek, thinking is on by default. `reasoning_effort=max` selects Think
Max only with sufficient context; otherwise it falls back to normal thinking.
`xhigh` maps to normal thinking, not Think Max. Use `think:false`, a disabled
thinking object, or a non-thinking model alias for direct answers.

## Multiple sessions

```sh
./ds4-server --ctx 4096 --batched-session 4
```

Without `--batched-session`, there is one resident session. With it, the server
preallocates independent KV states and queues requests when all slots are busy.
Choose context and slot count together: a context that fits once may not fit
four times. Idle slots can be cached before reuse; active requests are not evicted.

Where the model supports it, the slots share one prefill workspace instead of
each keeping its own, so an extra slot costs only its caches. That matters most
for Qwen3.8 Flash Next, whose transients are sized by the prefill chunk rather
than by the context: at the default chunk they run to several GiB per session.
The startup line reports both figures.

| Backend/model | Decode execution |
| --- | --- |
| Metal, resident Flash | Native shared-expert/QKV batching where supported |
| Metal, resident V4.1 Flash | Native decoding for 2-8 sessions |
| Metal RDMA TP, V4.1 Flash | Native decoding for 3-8 sessions; ordered fallback for two |
| Metal SSD streaming, V4.1 Flash | Ordered fallback |
| Metal, GLM 5.2 | Ordered fallback |
| Metal, GLM 5.3 | Native batching through 2051 visible tokens; ordered fallback afterward |
| Metal, Qwen3.8 Flash Next with resident weights | Native batching of the shared work; recurrent state, caches and PLE history stay per session |
| CUDA, supported multi-GPU Flash TP layout | Native grouped decode and mixed prefill/decode |
| Metal, Qwen3.8 Flash Next with SSD expert streaming | Ordered fallback with per-session streaming workspaces |
| Single-GPU CUDA, including Spark | Ordered fallback |

Fallback executes the rows separately. It provides concurrency and scheduling
fairness, not the aggregate speedup of native batching. Native grouping may
change floating-point reduction order slightly. V4.1 sessions containing images
use the ordered fallback.

Long prefills yield to active decoders in bounded intervals, normally 128
tokens. `--mixed-prefill-quantum N` changes that interval for testing. While
nothing is decoding, a V4.1 slot prefills in the engine's own chunk.
Session-batched serving uses ordinary target decoding, except Qwen3.8 on
Metal, where `--mtp` also batches speculative decoding with resident weights
and uses ordered speculative cycles with SSD expert streaming. Its
`--mtp-exact-sampling` mode uses ordinary batches for nonzero-temperature
requests. Other models do not use MTP/DSpark while session batching is active.
For the eight-L40S example, see [CUDA GPUs](CUDA_MULTI_GPU.md#serve-multiple-users).

## Images

For Qwen4-35B-A3B, start `ds4-server` with either the Q4 or the BF16 GGUF.
The server loads the built-in encoder at startup. For models with a
separate encoder, pass the matching `--vision FILE` as described in the
[model guide](MODELS.md#vision).

OpenAI chat and Responses accept inline PNG/JPEG data URIs. Anthropic accepts
base64 image sources. Remote URLs and server-side file paths are rejected.
Image blocks preserve their order. A request can contain up to 256 images
and the HTTP body can be at most 64 MiB, including base64 overhead.

With DeepSeek V4.1 you can keep sending the complete conversation after
each tool call. If the text and images match a live prefix, the server skips
the vision encoder for those images. On two Macs it also skips copying their
rows to the second Mac. Changing an earlier image, even to another of the
same size, invalidates that prefix.

For replays the server also keeps a separate cache of image embeddings.
It grows on demand up to 1/128 of physical memory, with a minimum budget
of 128 MiB and a maximum of 1 GiB. Live prefix reuse still works if images
fall out of this cache. For streaming V4.1 requests the server sends
keepalives between images during long encoding runs.

## Disk KV cache

Disk caching saves useful prefixes across slot reuse and server restarts:

```sh
./ds4-server --ctx 100000 \
  --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

Clients can resend complete conversation histories. The server first tries
the live token prefix, then compatible rendered-text prefixes from disk, and
prefills the new suffix. With multiple slots, each slot has its own live state;
disk is the additional persistence layer, not the only way to retain sessions.

TP cache loading rebuilds the saved token prefix on both ranks. It is not an
instantaneous restoration of both GPUs. Pipeline loading redistributes the
saved layer state over its route.

Defaults are intended to avoid saving fragile token boundaries. For unusual
workloads, the controls are `--kv-cache-min-tokens`,
`--kv-cache-cold-max-tokens`, `--kv-cache-continued-interval-tokens`,
`--kv-cache-boundary-trim-tokens`, and `--kv-cache-boundary-align-tokens`.
Check `./ds4-server --help` for their defaults.

Quantization variants may share compatible prefixes. Add
`--kv-cache-reject-different-quant` for same-quant reuse only.
Cache files contain prompt text and model state: treat the directory as
private. It is disposable; stop the server before clearing it.

## Tool history and debugging

For DeepSeek, the server preserves sampled DSML tool blocks and assigns
unguessable tool IDs. Replaying those IDs avoids retokenizing a differently
formatted JSON history. The bounded replay map can be stored in cache files.
When exact replay is unavailable, canonical rendering may require rebuilding
part of the prefix.

`--tool-memory-max-ids` bounds this map.
`--disable-exact-dsml-tool-replay` disables it for diagnostic comparisons.
Use `--trace /tmp/ds4-trace.txt` to record prompt rendering, cache decisions,
generated text, and tool-parser events. Traces can contain sensitive content.

Cache formats are implementation details. The current header and extension
definitions are in [ds4_kvstore.h](../ds4_kvstore.h) and
[ds4_kvstore.c](../ds4_kvstore.c); model-specific payload handling is in
[ds4.c](../ds4.c).
