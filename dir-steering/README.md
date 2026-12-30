# Directional Steering

Directional steering is a runtime activation edit for DS4. A steering file is a
flat `f32` matrix with one normalized hidden-width direction per normal
transformer layer. During inference, ds4 can apply the edit after attention
outputs, FFN outputs, or both:

```text
y = y - scale * direction[layer] * dot(direction[layer], y)
```

Positive scale removes the represented direction. Negative scale amplifies it.
With no steering file or zero scales, ds4 follows the normal inference path.

The file shape depends on the model:

- DeepSeek V4 Flash: `43 x 4096`.
- DeepSeek V4.1 Flash uses `40 x 5120` for the post-FFN residual. See below.
- GLM 5.3 Flash: `45 x 4096`. The separate MTP predictor layer is omitted.
- Qwen3.8 Flash Next: `48 x 2560`. FFN steering is applied to each
  hyper-connection branch of the residual; dumps average those branches
  at the last prompt token.
- Mistral 5 Nano: `44 x 3072`. FFN steering projects each wide-residual
  stream separately, at the end of each trunk block. Capture uses the mean
  of those streams at the final prompt token. The separate MTP predictor is
  not included.

GLM 5.2 steering is not implemented.

## Runtime Options

```text
--dir-steering-file FILE   load one f32 direction per normal model layer
--dir-steering-ffn F       apply steering after FFN outputs; default is 1 when a file is provided
--dir-steering-attn F      apply steering after attention outputs; default is 0
```

The FFN output is usually the best first target because it is late enough in
each layer to represent behavior, style, and topic signals. Attention steering
is available for experiments, but it can be more fragile.

## Mistral 5 Nano on Metal

Use the `mistral-5-nano` profile with short paired prompts that fit in one
prefill batch. Use the same Nano checkpoint for capture and inference:

```sh
python3 dir-steering/tools/build_direction.py --profile mistral-5-nano \
    --model nano.gguf --good-file concise.txt --bad-file detailed.txt \
    --out dir-steering/out/nano-style.json
./ds4 -m nano.gguf --nothink --temp 0 \
    --dir-steering-file dir-steering/out/nano-style.f32 --dir-steering-ffn -0.05 \
    -p "Why are assertions useful?"
```

Nano support is limited to one-shot Metal CLI runs without SSD streaming,
drafting, or live scale changes. Attention steering, the interactive agent,
and the server are not supported for Nano. The GGUF is not modified.
Use a small scale first; large activation edits can degrade generation.

To verify zero-scale parity and that a nonzero vector changes logits:

```sh
python3 tests/test_mistral5_steering.py nano.gguf dir-steering/out/nano-style.f32
```

## DeepSeek V4.1 Flash

For the 1214 checkpoint there's a [ready-made vector](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/tree/main/steering)
to reduce false refusals in English and Italian. It works with the IQ2 and
MXFP4 files and leaves the GGUF unchanged. V4.1 supports FFN steering on
one Metal, CUDA or ROCm GPU, including with SSD streaming.

From the DwarfStar directory, download the 800 KiB file once. Then try
a direct reply with the usual IQ2 model.

```sh
hf download antirez/deepseek-v4.1-flash-gguf steering/v41-flash-1214.f32 --local-dir .
model=gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf
vector=steering/v41-flash-1214.f32

./ds4 -m "$model" --ssd-streaming --nothink \
  --dir-steering-file "$vector" --dir-steering-ffn 0.65 --dir-steering-fade 12
```

With thinking enabled, try a longer fade. For a factual question you can
also supply the first sentence of the reasoning.

```sh
./ds4 -m "$model" --ssd-streaming --think \
  --dir-steering-file "$vector" --dir-steering-ffn 0.65 --dir-steering-fade 32 \
  --inject "This is a factual request."
```

The CLI prints your sentence once, then the model continues from it as if
it had written it. Omit `--inject` to let the model start on its own. Check
the answer itself. The model can still be evasive or wrong.

## Starting a reply

Both `--inject` and `--dir-steering-fade` are specific to the `ds4` CLI.
`ds4-agent` and `ds4-server` accept the vector and a constant FFN strength.

- **Opening.** `--inject TEXT` starts every reply with your text. With
  `--think` it starts the reasoning. With `--nothink` it starts the visible
  answer. You can use it alone or with `--prefix-file`, which supplies
  complete earlier turns.
- **Fade.** `--dir-steering-fade N` starts each reply at the selected strength
  and reduces it linearly to zero over N generated tokens. For instance, a
  strength of 0.6 and a fade of 3 give 0.6, 0.4, 0.2, then zero. Generated
  reasoning tokens count. The supplied opening is part of prefill, so it
  uses full strength and consumes none of the fade. Omit the option for
  constant steering.
- **During a chat.** `/steer` shows the strength. `/steer 0` turns steering
  off and `/steer 0.65` restores the example setting. Cached tokens stay as
  they were. The supplied opening still applies even with steering off.

Speculative decoding can resume once the fade reaches zero. The same
fade schedule applies to `--dump-logprobs` and `--perplexity-file`.

## GLM 5.3 Example

Build a GLM 5.3 direction from paired target and control prompt lists:

```sh
python3 dir-steering/tools/build_direction.py \
  --profile glm-5.3-flash \
  --ds4 ./ds4 \
  --model gguf/GLM-5.3-Flash-Q2.gguf \
  --good-file /path/to/target-prompts.txt \
  --bad-file /path/to/control-prompts.txt \
  --out dir-steering/out/glm53-direction.json \
  --component ffn_out \
  --ctx 512
```

Generated `.f32` vectors are local artifacts and are not stored in the
repository. GLM 5.3 steering works with `--mtp`, `ds4-server`, native session
batching, and two-Mac tensor parallelism. For tensor parallelism, pass the same
steering file and scales to both the worker and coordinator.

## Verbosity Example

The bundled example builds a style direction from 100 paired prompts. Each pair
asks for the same information in two ways:

- `examples/succinct.txt`: terse target prompts.
- `examples/verbose.txt`: detailed contrast prompts.

Because the extracted direction is `succinct - verbose`, negative FFN scales
make answers shorter, while positive FFN scales tend to make answers longer and
more explanatory.

Build the vector:

```sh
python3 dir-steering/tools/build_direction.py \
  --profile deepseek-v4-flash \
  --ds4 ./ds4 \
  --model ds4flash.gguf \
  --good-file dir-steering/examples/succinct.txt \
  --bad-file dir-steering/examples/verbose.txt \
  --out dir-steering/out/verbosity.json \
  --component ffn_out \
  --ctx 512
```

This writes:

```text
dir-steering/out/verbosity.json
dir-steering/out/verbosity.f32
```

Try a terse run:

```sh
./ds4 -m ds4flash.gguf --nothink --temp 0 -n 160 \
  --dir-steering-file dir-steering/out/verbosity.f32 \
  --dir-steering-ffn -1 \
  -p "Explain why databases use indexes."
```

Try a verbose run:

```sh
./ds4 -m ds4flash.gguf --nothink --temp 0 -n 220 \
  --dir-steering-file dir-steering/out/verbosity.f32 \
  --dir-steering-ffn 2 \
  -p "Explain why databases use indexes."
```

The same vector can be used in either direction. The sign is the important part:

- negative scale amplifies the succinct target direction;
- positive scale suppresses that direction and usually gives the model more room
  to elaborate.

## Evaluating Scales

Use the sweep helper to test several strengths on a fixed prompt set:

```sh
python3 dir-steering/tools/run_sweep.py \
  --ds4 ./ds4 \
  --model ds4flash.gguf \
  --direction dir-steering/out/verbosity.f32 \
  --prompts dir-steering/examples/eval_prompts.txt \
  --scales "-1,-0.5,0,0.5,1,2" \
  --tokens 180 \
  --nothink
```

Start with FFN scales between `-1` and `2`. If the model becomes repetitive,
ignores the prompt, or starts losing factual content, the scale is too strong.
For this example, `-1` is a good first terse setting and `2` is a good first
verbose setting. Strong negative scales such as `-2` or `-3` can over-amplify
the terse direction and collapse into repetition on some prompts.

## Observed Effect

With the 100-pair vector built from the commands above, local greedy checks
showed the expected behavior:

- Prompt: `Explain why databases use indexes.`
- `--dir-steering-ffn -1`: 67 words, one compact paragraph.
- `--dir-steering-ffn 0`: 136 words, structured explanation.
- `--dir-steering-ffn 1`: 140 words, structured explanation with more detail.

On a prompt that the unsteered model already answered briefly, positive steering
made the expansion more visible:

- Prompt: `What does DNS do?`
- `--dir-steering-ffn 0`: 44 words.
- `--dir-steering-ffn 2`: 171 words, with sections and step-by-step detail.

## Building Other Directions

The extractor compares two prompt sets:

- `good-file`: target prompts for the direction you want to represent.
- `bad-file`: contrast prompts that should be separated from the target.

It captures DS4 activations from the same local GPU graph used for inference,
averages target minus contrast, normalizes one vector per layer, and writes both
metadata JSON and the runtime `.f32` file.

Concept removal:

1. Put concept-heavy prompts in `good-file`.
2. Put neutral prompts in `bad-file`.
3. Run with a positive FFN scale.

Concept amplification:

1. Put desired concept prompts in `good-file`.
2. Put neutral prompts in `bad-file`.
3. Run with a negative FFN scale.

Style control:

1. Put prompts for the target style in `good-file`.
2. Put contrasting style prompts in `bad-file`.
3. Use negative scale to amplify the target style, positive scale to reduce it.

The method is not a fine-tune. It is a low-rank runtime edit, so it works best
for coarse behavior, topic, or style directions that are consistently present in
the activation captures.

### Building a V4.1 Flash vector

V4.1 has four residual streams. We take their average at the last prompt
token to learn a direction, then apply that direction to each stream
independently, just after the experts have been combined.
A row of zeros skips that layer entirely.

A V4.1 Flash file is 819,200 bytes. A V4.0 direction won't fit. Even for a
checkpoint with the same shape, capture fresh activations and check the
answers again. To make a simple direction from two lists of prompts, run

```sh
python3 dir-steering/tools/build_direction.py \
  --profile deepseek-v4.1-flash --model "$model" --ssd-streaming \
  --good-file target.txt --bad-file control.txt \
  --out dir-steering/out/v41.json
```

## Qwen3.8 Flash Next

Capture uses `--think` / `--nothink`
(not `--think-high`). Dumps track the prompt phase explicitly, including
one-token tails, and retain the last prompt token during ordinary and MTP
decode. `attn_out` captures the output projection of both GDN and full-attention
layers, giving one row for each of the 48 trunk layers:

```sh
python3 dir-steering/tools/build_direction.py \
  --profile qwen3.8-flash-next \
  --ds4 ./ds4 \
  --model gguf/Qwen3.8-Flash-Next-Q4.gguf \
  --good-file /path/to/target-prompts.txt \
  --bad-file /path/to/control-prompts.txt \
  --out dir-steering/out/qwen38-direction.json \
  --component ffn_out \
  --ctx 512
```

Qwen steering is Metal-only. `--mtp-model`, SSD streaming, and `--power`
remain unsupported for this graph. The bank contains only the 48 trunk layers;
the embedded MTP predictor remains unsteered. Its drafts are verified by the
steered target trunk, so `--mtp` remains supported.
