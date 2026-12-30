# ds4-m1: DeepSeek V4.1 Flash 1214 on one 64 GB Mac

**A model of 544 billion expert weights as a coding agent in your terminal, and as a local server, on one M1 Max with 64 GB.** At two bits a weight its 15,360 experts take 137 GB, twice the memory of the machine. The engine keeps the experts your work uses in memory and reads the others from the SSD while the GPU computes.

**Since 28 December 2026 the agent, the server and the command line are those of [antirez/ds4](https://github.com/antirez/ds4)** (`f2593ef8`): his screen, his commands, his tools, his options. What is made here is the engine under them, the [model pack](https://huggingface.co/ivp5/DeepSeek-V4.1-Flash-1214-ds4m1) and the few additions listed below. The model can look at pictures now.

| On an M1 Max with 64 GB, 28 December 2026 | |
| --- | --- |
| Writing, a whole session of the agent | 38.8 and 39.8 tok/s in two sessions |
| Reading | 335 to 443 tok/s in long pieces, 270 at 800 to 1,600 tokens |
| A question about a picture | 5 to 12 s from the question to the end of the answer |
| Start | half a second; the very first one some 20 s, it reads its instructions once |
| Endless repetition | 16 of 16 recorded loops end by themselves |

These speeds are with experts of negligible effect left out, which is how the programs start (`--skip-negligible on`); with every expert waited for they are about half. The solve rates that stood here before were measured with this repository's earlier agent and have not been repeated with antirez's.

## Start

You need a Mac with an M1 Max and 64 GB (nothing else has been measured), the Xcode Command Line Tools and 270 GB free on the internal SSD.

```sh
git clone https://github.com/ivp5/ds4-m1.git
cd ds4-m1
make deepseek-setup
```

This builds three programs, fetches the [model pack](https://huggingface.co/ivp5/DeepSeek-V4.1-Flash-1214-ds4m1) (263 GB, the image encoder is in it) and checks every file against its SHA-256; then everything is ready, pictures too. Interrupted, it goes on where it stopped. `make deepseek-plan` only says what is missing, `DEEPSEEK_MODEL_DIR=/path make deepseek-setup` puts the pack somewhere else.

**To update,** in the same directory:

```sh
git pull
make deepseek-setup
```

The programs are built anew. Of the model only files that are new or have changed are fetched: from the version of the morning of 28 December to this one that is the image encoder, 1 GB, and nothing else.

## The agent

In the directory of a project:

```sh
~/ds4-m1/m1max/ds4-agent
```

Say in plain words what you want. It shows its thinking, reads, searches and edits files and runs what your project runs. To show it a picture, name the file: "what does the chart in sales.png say?" Ctrl+C stops it. `/help` lists the commands, among them `/new`, `/save`, `/list`, `/switch`, `/compact` and `/think`. `--ctx 200000` gives it a longer memory than the usual 100,000 tokens.

What stands here beside antirez's own commands and options:

| | |
| --- | --- |
| `/vision on\|off` | whether the model can look at pictures; on from the start. The encoder takes no memory before the first picture; `off` gives its 1 GB back |
| `/e5b` | an experiment, off at every start, [below](#e5b-an-experiment) |
| `--trash on\|off` | `rm` in the model's commands moves files to the Trash; on from the start. `/bin/rm`, `find -delete` and programs still delete |
| `--skip-negligible on\|off` | leaves out experts whose effect on the answer is negligible; on from the start. About twice as fast. No task test has shown a loss, only a small shift in the probabilities of tokens |
| `--keep-experts on\|off` | keeps the experts in memory after quitting, at most six hours, for a faster next start; off from the start |

## The server

```sh
~/ds4-m1/m1max/ds4-server --port 8000 --ctx 200000
```

It speaks the interfaces of OpenAI (chat, completions, responses) and Anthropic (messages), streamed, with tools and pictures. `--e5b off|on|N`, `--skip-negligible` and `--keep-experts` are its additions here.

| Program | Command, in your project |
| --- | --- |
| Claude Code | `ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=deepseek ANTHROPIC_SMALL_FAST_MODEL=deepseek ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek CLAUDE_CODE_MAX_CONTEXT_TOKENS=200000 claude` |
| Codex | `codex -m deepseek -c 'model_provider="ds4"' -c 'model_providers.ds4={name="ds4",base_url="http://127.0.0.1:8000/v1",wire_api="responses"}' -c model_context_window=200000` |
| OpenCode | `OPENCODE_CONFIG_CONTENT='{"provider":{"ds4":{"npm":"@ai-sdk/openai-compatible","options":{"baseURL":"http://127.0.0.1:8000/v1","apiKey":"local"},"models":{"deepseek":{"limit":{"context":200000,"output":32768}}}}}}' opencode -m ds4/deepseek` |

One engine at a time: agent and server do not run beside each other. When other programs need the memory the engine gives experts back, and it refuses to start, or ends itself, when the Mac runs short.

## /e5b, an experiment

**Off at every start.** It is meant to make the model decline less often. The attention output of the full model was compared with that of [DEFUSED-FP8](https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-1214-DEFUSED-FP8), and one direction was kept for each of the layers 14 to 39. The number says how much of the output along those directions the engine subtracts. Ordinary answers change too. Nobody has measured by how much the model declines less with this build.

At the prompt of `ds4-agent`, also while it writes; the strength holds from the next token on, and nothing is read again:

| You type | What happens |
| --- | --- |
| `/e5b` | shows the strength, and whether the model may run commands |
| `/e5b 0.5` | subtracts about half |
| `/e5b on` | subtracts nearly all (0.9986) |
| `/e5b off` | back to the model as it is; whether it may run commands stays as it was |
| `/e5b 0.5 text` | half, and the model runs no commands |
| `/e5b tools` | commands are allowed again |

What was read before the change stays as it was read. How much weaker a change in the middle of a conversation works than one at its start has not been measured.

**Read what you do not trust with `text`**, also at strength 0 (`/e5b 0 text`). In an earlier build, at the much larger strength 4.35, the agent obeyed instructions planted in a project's files in 10 of 13 attempts, without the change in 4 of 13. For `on` there is no number.

The server takes the strength when it starts: `~/ds4-m1/m1max/ds4-server --e5b 0.5`.

## Loops

The full model does not leave a circle by itself: with every identical round the next one becomes likelier. Two changes in how the engine computes take the cause away, in the agent, the server and the command line alike; nothing is inserted into a thought and no answer is cut off. (antirez's agent has a rule of its own beside them, `/loop-escaping`.)

- **In the attention.** Sixteen tokens that come again, unasked, lose their older place among the 512 the model may look back at, and when a whole round has come again the window reads one round only. The next copy no longer finds more evidence for itself.
- **In the draw.** The engine keeps the surprise of every word. A copied passage that has gone round *k* times is left with probability 1 − (1 − u)<sup>k</sup>, where *u* is the largest doubt the model itself had in that passage when it wrote it first. A list whose lines have become foretellable may end at every new line with the best chance its end has had.

A repetition you ask for is not touched, because the model has no doubt about it. Sixteen recorded loops without an end (the longest 13,820 words), forced into their third round and let go, all ended by themselves. Of sixteen wanted repetitions fourteen came out exactly, among them seventy rows copied with one of them changed; the other two miscounted (125 words for 100, 61 lines for 60). Both were measured with the build of the morning of 28 December, which computes the same way.

## How it fits

- **Two bits, twelve taps.** An expert's weight is a filter over two planes of signs; the GPU counts bits instead of multiplying. Every expert is written against the full model's own activations on some two million tokens of agent sessions, code, conversations and documents.
- **Experts are paid for.** A missing expert is read (8.9 MB) while the GPU works on what is there. A pass waits for it only when its share of the answer is worth the milliseconds. A learned map names the experts of the next layers ahead of time.
- **A draft model** taught on sessions of a coding agent proposes up to three tokens, the large model checks them in one pass, and every draw follows the large model's own distribution.
- **Neural Engine and processor** take their part of a long read: the shared experts and the attention's matrices of twenty layers.
- **Conversations stay.** Their state is kept on the SSD; `/switch` goes on without reading them again.


## antirez/ds4

Everything outside `m1max/` is [antirez/ds4](https://github.com/antirez/ds4) as of `f2593ef8` (27 December 2026), unchanged: his engine for other machines and models, with Metal, CUDA and ROCm. `m1max/` holds his agent, server and command line of the same commit on an engine for one model and one machine, which grew out of his. The presets of this repository for DeepSeek V4.1 Flash 1017 and Tencent Hy4-flash are on the branch [1017-hy4](https://github.com/ivp5/ds4-m1/tree/1017-hy4), as they were.

<details>
<summary>The README of antirez/ds4</summary>

<p align="center">
  <img src="logo.svg" alt="DwarfStar logo" width="220">
</p>

**DwarfStar** aims to be the best way to run a few excellent large
language models on consumer hardware (that is, hardware that people
can actually own). To reach this goal, we are building
a small native inference engine optimized first for
**DeepSeek V4 Flash** (including the experimental vision model),
**DeepSeek V4.1 Flash**, **[Mistral 5 Nano and Flash](docs/MODELS.md#mistral-5)**,
**GLM 5.3 and 5.3 Flash** and **Qwen4-35B-A3B**. You can still run existing
DeepSeek V4 PRO, GLM 5.2 and Qwen3.8 Flash Next files.
The code is self-contained and
deliberately narrow, not a general GGUF runner: you need to use the
GGUF files the project produces, that are part of the project
itself.

We test things in integration: model loading, prompt rendering,
tool calls, KV state, the HTTP server, and the coding agent are built and tested together.
The repository also includes tools and data for GGUF, imatrix, quality, and speed.

## Supported hardware

* **Metal**, the primary target, on Macs with 64 GB (for Qwen4 or Mistral 5 Nano) and 96 GB or more (for DeepSeek and GLM). Smaller machines can use SSD streaming. SSD streaming is also needed in order to run very large models such as full GLM 5.x (not Flash) on 128GB systems.
* **NVIDIA CUDA**, the DGX Spark is our main gaol. DwarfStar also supports multi-GPU systems that are not supported by other backends, for instance it can run DeepSeek v4 Flash on Ada Lovelace cards.
* **ROCm** on Strix Halo systems such as the Framework Desktop.

This project would not exist without **llama.cpp and GGML**, make sure to read
the acknowledgements section, a big thank you to Georgi Gerganov and all the
other contributors.

**Model support is intentionally opportunistic**. The project follows the best open
weights for useful local machine sizes, especially 128 GB laptops and 256/512 GB
workstations. A model may be removed when a better replacement arrives.

# So, what can I do with this software?

* You can run a very capable models in your consumer hardware, a MacBook, a DGX Spark, or a Strix Halo for example. Even if you have not enough RAM, with SSD streaming, you can run it at a decent speed.
* You can use multiple CUDA cards as a multi-user LLM server. Ada Lovelace, including L40S, is supported: newer models can run here even when their other inference implementations require newer GPUs. Our eight-L40S Flash setup has reached about 126 t/s aggregate generation with 16 sessions.
* Using two 128 GB Macs connected with RDMA, you can run 4-bit DeepSeek Flash or GLM 5.3 Flash with tensor parallelism.
* You can also use pipeline paralellism to glue together multiple systems to sum their RAM and run larger models.

## Motivations

* Capable open-weight models now fit on high-end personal machines.
* DeepSeek V4 and V4.1 Flash tolerate aggressive routed-expert quantization.
* Compressed KV caches and fast local SSDs make long contexts practical.
* The idea of an inference system specialized for a few models.

# AI full disclosure

* This software is developed with **strong assistance from AI coding agents** and with humans leading the ideas, testing, and debugging. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you. The acknowledgement below is equally important: this would not exist without `llama.cpp` and GGML, largely written by hand.

## Acknowledgements to llama.cpp and GGML

`ds4.c` does not link against GGML, but it **exists thanks to the path opened by the
llama.cpp project and the kernels, quantization formats, GGUF ecosystem, and hard-won
engineering knowledge developed there**.
We are thankful and indebted to [`llama.cpp`](https://github.com/ggml-org/llama.cpp)
and its contributors. Their implementation, kernels, tests, and design choices were
an essential reference while building this DeepSeek V4 specific inference path.
Some source-level pieces are retained or adapted here under the MIT license: GGUF
quant layouts and tables, CPU quant/dot logic, and certain kernels. For this
reason, and because we are genuinely grateful, we keep the GGML authors copyright
notice in our `LICENSE` file.

## Two-bit experts

For DeepSeek V4.1 Flash and Mistral 5 Nano and Flash we tried the
trellis quantization technique described by Liu Liu ([@liuliu](https://x.com/liuliu/status/2135233272477331671))
in *LLM & Quantization*. Two bits per weight needn't limit you to four
possible values. The bits used for the previous weights help select the
value of the current one. When making the GGUF we pick the best sequence
of codes for 16 weights at a time. At inference time the GPU can look up
each weight independently.

We keep the old encoding for any block where it does a better job.
This gave us lower perplexity for exactly the same number of bytes.
If you want the smallest file for one of these models,
I would get the TQ2 version. Pick one of the following commands.

```sh
./download_model.sh ds41f-tq2
./download_model.sh mistral5-nano-tq2
./download_model.sh mistral5-flash-tq2
```

These files use two new DwarfStar tensor types, so rebuild before
using them. The old GGUFs still work. For DeepSeek on two DGX Sparks
use `ds41f-q2`. See the [recipe and measurements](gguf-tools/ds41-fit/README.md).

## Status

The software is currently very fast changing. Consider it beta quality.
Before each release, a big QA run is executed, however instabilities
and regressions are definitely possible.

# How to use this project?

I (Salvatore) believe that the way projects should be shipped and used changed because of AI. The main differences today are:

1. With AI, users can modify the software in significant ways with low efforts, costs, and even lacking deep domain knowledge about the task they want to accomplish. For instance, a DwarfStar user with a specific hardware setup can ask a coding agent to improve the inference speed of this software for the specific hardware setup, asking the model to reach the maximum prefill and generation speed without impacting correctness, and also asking to do a deep QA pass.
2. Similiarly, because of "1", software may be shipped in a different way than before. It must be more a working template for the biggest use cases, without trying to cover every possible setup. If DwarfStar showcases a few good implementations of tensor parallel execution, the code will work as a rail for implementing the same feature in specific conditions, for a new model, and so forth.

So, while this project attempts to be usable for the featured models and the most common hardware setups, I ask you, if you have access to coding agents, to consider using coding agents as an interface to discover the project, make modifications, create personalized setups. This way you can likely do more than what we ship, and certain things that are not documented or implemented, and that you require, are potentially very easy to achieve.

## Start Here

```sh
git clone https://github.com/antirez/ds4.git
cd ds4
```

Choose your build. The platform guides cover prerequisites, memory sizing,
and hardware-specific setups:

| Platform guide | Build |
| --- | --- |
| [Metal on Apple Silicon](docs/METAL.md) | `make` |
| [DGX Spark](docs/DGX_SPARK.md) | `make cuda-spark` |
| [Strix Halo / Framework Desktop](docs/STRIX_HALO.md) | `make strix-halo` |
| [One or more CUDA cards, including Ada/L40S](docs/CUDA_MULTI_GPU.md) | `make cuda-generic` |

For a first run on a 96 or 128 GB machine, download DeepSeek V4 Flash Q2:

```sh
./download_model.sh ds4f-q2
```

Downloads go in `gguf/`. Repeat the command to resume an interrupted download.
Leave memory for the context and runtime buffers as well as the model.
See [other models](docs/MODELS.md) or use [SSD streaming](docs/SSD_STREAMING.md)
on a smaller Mac.

## Everyday Use

Once built and with a model downloaded:

```sh
./ds4
./ds4 -p "Explain Redis streams in one paragraph."
./ds4-agent
./ds4-server --ctx 32768
```

The default model is `ds4flash.gguf`, a link updated by main-model downloads.
Pass `-m FILE` to choose explicitly. Commands normally run from the repository
root; use `--chdir /path/to/ds4` when launching elsewhere.

The server listens at `http://127.0.0.1:8000` by default; see [serving](docs/SERVER.md)
for API access and multiple sessions.

The interactive CLI keeps a multi-turn conversation. Use `/help`, `/read FILE`,
`/ctx N`, and `/quit`. Ctrl+C interrupts generation and returns to the prompt.
Run each binary with `--help` for its full options.

### Native coding agent

By default `ds4-agent` runs inference directly, without a separate HTTP server. It keeps
the token history and live model state together, shows prefill progress, and
uses the model's native tool format. DeepSeek and GLM have their own templates.

Use `/hints on` for occasional, brief explanations of the programming choices
behind the work, and `/hints off` to stop them. Changes take effect at the next
conversation boundary without rebuilding the cached context. New and resumed
sessions start with hints off.

Sometimes a model gets stuck repeating the same passage while thinking.
The agent looks for passages up to 2,048 tokens long that repeat verbatim
at least three times and cover at least 384 tokens in a row. When it finds
one, it adds a short sentence pointing out the loop and closes the thinking
block. The model can then reply or call a tool.

The model can also get stuck across tool calls. After three identical
rounds in a row the agent asks it to change approach. If the fourth
round is still identical, the agent gives you back the prompt (or exits
with an error in non-interactive mode). Repeating a command is fine.
It takes at least 128 thinking tokens per round and an exact match of
the whole reply, tool arguments and results to trigger this check.
We ignore shell job numbers, PIDs and elapsed time. Running jobs,
`bash_status`, `bash_stop` and image results are left alone.

Loop escaping is on by default for all models. Use `--no-loop-escaping` to
start with it off. You can also type `/loop-escaping off` or
`/loop-escaping on` while the model is working, or just `/loop-escaping`
to check the current setting.

The agent can look up an earlier exchange with ordinary shell commands. For
example, `grep -nF 'build failed' "$DS4_CHAT_LOG"` finds the original lines
even after context compaction. The file lives under `~/.ds4/chatlogs/` and
records each line of your messages and the agent's replies with a turn number
and a speaker. Tool entries include the name, path when available, and outcome.
For shell commands you can also grep for the job number and up to 160 bytes
of the first command line. Any credentials in that preview stay in the log
in plain text. The log omits private reasoning and tool output.

Each new chat gets its own file. When you resume a saved session, the new log
starts with the history up to that save. For sessions saved by older versions,
the agent can recover only the messages still in the saved context. The logs
stay on disk after exit and are readable only by your user by default.

Sessions are stored in `~/.ds4/kvcache`:

| Command | Action |
| --- | --- |
| `/save` | Save the current session |
| `/list` | List saved sessions |
| `/switch <sha>` | Resume a session |
| `/del <sha>` | Delete a saved session |
| `/strip <sha>` | Keep text and title, removing the large KV payload |

Compatible local KV snapshots avoid rebuilding the prompt. Stripped sessions
and network TP restores require prefill. When the current context contains
images, `/save` stores their original bytes in the session file along with
the tokens, skipping the KV snapshot. `/switch` runs the vision encoder and
prefills the conversation again. You need the same model with vision enabled,
but you can move or delete the original images. Saved conversations and
traces may contain private information.

For Pi, OpenCode, Codex CLI, or Claude Code, use `ds4-server` instead and follow
the [client setup guide](docs/CLIENTS.md).

#### Changing models in the middle of a chat

Sometimes I want to discuss a design with a bigger model, write the code
locally, then ask the bigger model to review the diff. There is no need to
copy and paste the conversation. From a running `ds4-agent`, try

```
/connect https://openrouter.ai/api/v1 mistralai/mistral-5-nano
```

Use `/local` to go back to your GGUF, and `/connect` without arguments to
return to the last endpoint. Each model sees the conversation so far,
including what the tools did. Switching back may take a prefill. The
agent keeps the local model loaded while you use the API.

You can also start without loading a GGUF.

```sh
./ds4-agent --api https://openrouter.ai/api/v1 -m mistralai/mistral-5-nano
```

In this case give `/local` the path to your GGUF the first time. Once a
local model is loaded, `/save` can save the chat in its format. The API
key is never needed to open the saved session.

Any server implementing Chat Completions with tools can be used. The base
URL includes the path up to, but excluding, `/chat/completions`. For a
server using `/v1` there is also `/connect HOST PORT [KEY [MODEL]]`. This
form uses HTTPS on port 443 and plain HTTP otherwise. To use TLS on a
different port supply the full URL. Use `/connect localhost 8080 - my-model`
for a local server with no key.

With `--api` you can set `DS4_API_KEY` in the environment. With `/connect`
write `@DS4_API_KEY` in place of the key to avoid showing it on the screen.
For OpenRouter and OpenAI you can just set `OPENROUTER_API_KEY` or
`OPENAI_API_KEY` respectively. Use only endpoints you trust. Your next
request sends the chat, including earlier tool output and images, and the
model can execute commands on this computer.

The provider controls generation. Features that require access to individual
tokens, such as escaping a loop during thinking, work only locally. Context
usage on the API is an estimate between responses. On Linux install the
libcurl development package and pkg-config before building for API support.
The local agent also builds without libcurl.

### Models, images, and speculation

[Models and vision](docs/MODELS.md) lists the supported downloads and memory
requirements. DeepSeek Vision Experimental uses a different checkpoint from
Flash 0731. GLM 5.3 Flash and DeepSeek V4.1 Flash use separate image encoders.

DeepSeek V4.1 Flash runs on Metal, CUDA and ROCm. Use Metal for vision.
For one 128 GB machine use `ds41f-tq2` with `--ssd-streaming`. With RDMA
you can keep the experts resident on two Macs (`ds41f-tq2`) or two
Sparks (`ds41f-q2`).
Engram tables remain on disk in every mode, so use a fast
local SSD. See the [model guide](docs/MODELS.md#deepseek-v41-flash) for downloads
and setup.

With the matching encoder passed as `--vision FILE`, use `/read image.png`
in the CLI or `view_image` in the native agent.

For [Mistral 5](docs/MODELS.md#mistral-5), run `./download_model.sh mistral5`
to compare the files before downloading anything. On a 128 GB machine
I'd start with `./download_model.sh mistral5-nano-best`. On a 64 GB Mac
I'd use `mistral5-nano-balanced`. Both have the image encoder built in.

In the Q4 version of **Qwen4-35B-A3B** only the routed experts are quantized.
The n-gram table takes up 38 GiB of the 62 GiB GGUF, but you can leave it
on the SSD. That's how we ran Q4 on the three machines we used for
development. We fed it the first 8,192 tokens of *I promessi sposi* and let
it write another 96. We used greedy decoding and a warm disk cache.
Speeds are in tokens/s.

| Machine | Read the prompt | Generate | Generate with `--mtp` |
| --- | ---: | ---: | ---: |
| M5 Max (40 GPU cores, Metal) | 1,832 | 69.2 | 79.3 |
| DGX Spark (CUDA) | 2,300 | 35.7 | 40.5 |
| Gorgon Halo (Radeon 8065S, ROCm) | 1,445 | 25.5 | 30.1 |

```sh
./download_model.sh qwen4-35b-q4k
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

How much `--mtp` helps depends on the text. When we tried 1,024 tokens
of C from Redis, the Mac went from 71 to 105 tokens/s, the Spark from
36 to 50 and Gorgon from 26 to 38.

If you want to keep the routed experts in BF16 too, download the
unquantized model (105.91 GiB). You can still leave the n-grams on the SSD.

```sh
./download_model.sh qwen4-35b-bf16
./ds4 -m gguf/Qwen4-35B-A3B-BF16.gguf
```

Both files include Qwen's BF16 vision encoder. Once you get the prompt,
try `/read image.png`. If you already downloaded the text-only version,
run the same download command again. It checks the file and downloads
just the extra 861 MiB.

See the [Qwen4 guide](docs/QWEN4_35B.md) for memory requirements, more
benchmarks and a comparison of the two models.

Speculative decoding is opt-in. GLM and Qwen use `--mtp`. V4 Flash DSpark
needs a matching support GGUF. Qwen4-35B uses exact sampling automatically.
See [speculative decoding](docs/SPECULATIVE_DECODING.md) for setup and
when to use `--mtp-exact-sampling` with the other models.

### Output and power

Thinking is enabled by default. Use `--nothink` or `/nothink` for direct
answers, and `--think` or `/think` to enable it again.
For V4.1, `ds4` and `ds4-agent` also accept
`--think-level 25` or `/think 25`: 1 to 100 sets the reasoning effort, and
0 disables thinking. `--think` selects 75, `--think-max` selects 100.
Changing the level in a conversation rebuilds its cached prefix.
DeepSeek defaults to temperature 1, top-p 1 and min-p 0.05. Mistral 5
uses the same settings except for min-p, which defaults to 0.005.
Use `--temp 0` for greedy output.

For DeepSeek V4, `--power N` trades throughput for lower sustained GPU load.
The default is 100. V4.1 and GLM currently require `--power 100`.

You can steer DeepSeek V4 Flash, V4.1 Flash, GLM 5.3 Flash and Qwen3.8
Flash Next with `--dir-steering-file FILE`. In the CLI and the local agent,
`/steer F` changes the strength for subsequent tokens without rebuilding
the KV cache. The CLI can also ease off automatically. For instance,
`--dir-steering-fade 32` brings FFN steering down to zero over the first
32 tokens of each reply. The [steering guide](dir-steering/README.md)
includes a [V4.1 Flash 1214 vector and examples](dir-steering/README.md#deepseek-v41-flash)
for direct replies and thinking mode.

`--prefix-file FILE` preloads complete `USER:` / `ASSISTANT:` pairs before
the live conversation. A turn marker must start a line, roles must alternate,
and the last turn must be `ASSISTANT:`. To supply just the first few words
of each reply, try `./ds4 --nothink --inject "Once upon a time" -p "Tell me a story."`
With thinking enabled, `--inject` starts the reasoning.

### Perplexity

How surprising is a piece of code to the model? You can try it on DwarfStar
itself and compare two quantizations of the same model.

```sh
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --perplexity-file ds4.c -n 1000
```

DwarfStar reads the first 32 tokens as context. Then, for each of the next
1,000 tokens, it measures the probability the model gave the token that
actually comes next in the file. The text is used as is, without any chat
formatting. `avg_nll` is log perplexity in nats per token and `ppl` is its
exponential. Lower means the model found the text more predictable.
Use the same file, tokenizer and number of scored tokens for both runs.
The prefix and the tokens you score must fit in `--ctx`.

## Capability Evaluation

`ds4-eval` runs embedded capability regression tests against a real GGUF.
These are DwarfStar integration checks, not official leaderboard scores.

```sh
./ds4-eval -m ds4flash.gguf --trace /tmp/ds4-eval.txt
./ds4-eval -m ds4flash.gguf --suite hard-smoke
./ds4-eval -m ds4flash.gguf --suite hard --retry-incomplete
```

The default suite is `core`; `--suite all` runs core and hard cases.
`--list-cases` lists tests without loading a model. `--plain` selects
non-interactive output, and `--regrade-trace FILE` scores an existing trace
without generating again. Sources and licenses are in [EVAL_DATA.md](EVAL_DATA.md).
For inference correctness and release checks, read [testing](docs/TESTING.md).

## Speed

This recorded DeepSeek V4 Flash Q2 sweep uses an M5 Max with 128 GB RAM,
2048-token continued-prefill intervals, and 128 greedy generation tokens per
frontier. It is a baseline, not a fresh benchmark of every commit.

![M5 Max Flash Q2 throughput](speed-bench/m5_max_ts.svg)

See [performance and benchmarking](docs/PERFORMANCE.md) for the full numbers,
DGX Spark results, comparison conditions, and benchmark commands.

## Detailed Guides

- [Models and vision](docs/MODELS.md): Flash, PRO, GLM, Qwen, and matching encoders.
- [Qwen3.8 Flash Next](docs/QWEN38_FLASH_NEXT.md): model setup, MTP, vision, and validation.
- [Qwen4-35B-A3B](docs/QWEN4_35B.md) covers the original BF16 model, calibrated Q4 expert weights and n-gram memory options.
- [SSD streaming](docs/SSD_STREAMING.md): run larger than RAM and size the cache.
- [Inference across machines](docs/DISTRIBUTED.md): two-Mac TP/RDMA and layer pipelines.
- [Speculative decoding](docs/SPECULATIVE_DECODING.md): DSpark, GLM and Qwen MTP, and sampling.
- [Serving](docs/SERVER.md): APIs, images, batching, and disk KV caches.
- [Coding agent clients](docs/CLIENTS.md): Pi, OpenCode, Codex CLI, and Claude Code.
- [Performance](docs/PERFORMANCE.md): reproducible measurements and recorded baselines.
- [Testing and development](docs/TESTING.md): regression tests, debugging, and model-building tools.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before sending a pull request.

## Logo

The DwarfStar logo was designed by hand by Salvatore Sanfilippo, made more
graphical with AI, and manually reworked by Ben Gnomino, whose human touch made
it rock.

</details>
