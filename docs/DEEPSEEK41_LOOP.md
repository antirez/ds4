# DeepSeek V4.1 Flash recurrent-depth experiment

This experiment runs the public R5-A recurrent-depth adapter on one resident
Metal text session. It runs layers 24–35 a second time, shares the encoder's
compressed KV, and gives the second pass its own 128-token sliding windows.
Layers 36–39 use the adapter after the repeated pass. The original GGUF is
reused as-is.

## Prepare the adapter

Download the contents of `checkpoints/r5a-000250` from
[the public adapter release](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash).
Keep `loop.json`, `entry.safetensors`, `core/adapter.safetensors` and
`coda/adapter.safetensors` in their original layout. The converter checks
their shapes and hashes against the manifest, verifies the tensor byte
ranges and writes a packed F32 adapter.

```sh
python3 gguf-tools/deepseek41_loop.py /path/to/r5a-000250 /path/to/r5a-000250.ds4loop
make ds4 ds4-server
DS4_V41_LOOP_ADAPTER=/path/to/r5a-000250.ds4loop \
  ./ds4 --metal -m /path/to/DeepSeek-V4.1-Flash.gguf --ctx 8192 \
  -p 'Write a Python function that merges two sorted lists.'
```

Set `DS4_V41_LOOP_OMEGA=0.3` to enable LoopCD-Hidden for the session. Its
default is zero. Start `ds4-server` with the same environment and model to
use the OpenAI-compatible endpoint. Use a single resident Metal text session.
With `--kv-disk-dir`, the server stores loop checkpoints under a subdirectory
identified by the local GGUF file, adapter contents, LoopCD weight and prefill mode.

```sh
DS4_V41_LOOP_ADAPTER=/path/to/r5a-000250.ds4loop DS4_V41_LOOP_OMEGA=0.3 \
  ./ds4-server --metal -m /path/to/DeepSeek-V4.1-Flash.gguf \
  --ctx 34816 --host 127.0.0.1 --port 8000 --kv-disk-dir /path/to/kv-cache
```

Set the context size to cover both the input and the requested output. The
`--ctx 34816` example leaves room for a 1,024-token prompt, 32,768 generated
tokens and another 1,024 tokens of headroom.

The default prefill processes tokens one at a time. Set
`DS4_V41_LOOP_BATCH_PREFILL=1` to try layer-major prefill for layers 0–23,
followed by the recurrent tail for each row. The batched prefix uses the
usual Metal batch reductions, so compare model quality with the target GGUF.

## Verify

`python3 gguf-tools/tests/test_deepseek41_loop.py` exercises the adapter
packer with small synthetic tensors.

`make test-deepseek41-metal` exercises the grouped LoRA, workspace entry,
and LoopCD kernels against CPU math. For a model-backed identity check, pack
a zero adapter with `--identity`. Compare `--dump-logits` for that adapter
with a run using `DS4_METAL_DISABLE_V41_LAYER_PREFILL=1` and no adapter.
Both runs then use the same token-by-token scheduling.

To compare WorkspaceEntry and grouped LoRA with the trainer reference,
download `src/fixtures/dsv41_loop_ref.safetensors` from
[the sushi reference commit](https://github.com/jasontitus/sushi/blob/ed360d663ee801775db8ab7a606d832b27556dbb/src/fixtures/dsv41_loop_ref.safetensors).
To verify loop checkpoint restoration, run the model-backed snapshot test
with the adapter enabled. Pass `8192` or `32768` after `--loop-snapshot` to
use that many actual prompt tokens before the save and continuation. Set
`DS4_V41_LOOP_BATCH_PREFILL=1` to exercise the batched prefix in this test.

```sh
make tests/test_deepseek41_metal tests/test_deepseek41_graph
python3 tests/pack_deepseek41_loop_reference.py dsv41_loop_ref.safetensors /tmp/loop-reference.f32
./tests/test_deepseek41_metal --loop-reference /tmp/loop-reference.f32
DS4_V41_LOOP_ADAPTER=/path/to/r5a-000250.ds4loop DS4_V41_LOOP_OMEGA=0.3 \
  ./tests/test_deepseek41_graph /path/to/DeepSeek-V4.1-Flash.gguf --loop-snapshot
```

The prefill comparison uses a prompt file of at least 128 tokens, times both
schedules and reports next-token agreement, KL divergence, and NLL difference
over the same scalar-generated continuation. The server test exercises a
second turn, a server restart with the same disk cache, and LoopCD isolation.

```sh
DS4_V41_LOOP_ADAPTER=/path/to/r5a-000250.ds4loop DS4_V41_LOOP_OMEGA=0.3 \
  ./tests/test_deepseek41_graph /path/to/DeepSeek-V4.1-Flash.gguf --loop-prefill-parity /path/to/prompt.txt
python3 tests/test_deepseek41_loop_server.py /path/to/DeepSeek-V4.1-Flash.gguf /path/to/r5a-000250.ds4loop
```

For a quality comparison, run the same model, context, prompt, and
sampling in three configurations. Use regular ds4, the adapter with
omega zero, and the adapter with omega 0.3. Record prompt and decode
throughput, total generation time, completion tokens, and the task score.
`DS4_METAL_MEMORY_REPORT=1` reports the peak tracked Metal tensor memory
when the session closes. The report accounts for mmap model views separately.

The adapter's [reference evaluation](https://github.com/jasontitus/dsv41-loop-eval)
used different base weights or quantization. Its task scores do not
establish a quality gain for a ds4 GGUF.
