# Amazon Ergo 1.0 hosted continuations

This fixture reuses the 100 short prompts and 12 long prompts from the DeepSeek V4.1 Flash router suite. OpenRouter served `amazon/ergo-1.0` on the pinned Morph FP4 route on December 2, 2026. Routing fallback was disabled. The original long prompts contain 2,191 to 25,909 Ergo tokens, including the chat template. [Model listing](https://openrouter.ai/amazon/ergo-1.0)

The manifests contain 112 reasoning openings and 111 visible answers. Each prompt has an opening slice of up to 24 sampled reasoning tokens. An answer slice starts immediately after the hosted reasoning and Ergo's `<ctrl2>` separator. A fresh standalone encoding of the rendered prompt must match the provider's original prompt count. The answer comparison also requires the token count of the exposed reasoning to match the provider's count. The slices end on a complete UTF-8 token boundary. Morph returned top-five log probabilities for visible answers. The scorer compares those values at positions where the provider and GGUF agree on the sampled token bytes.

The initial requests used temperature 1, low reasoning effort and a 512-token generation limit. If this budget expired before an answer appeared, a second request used 3,072 tokens. Case 065 also received a second request because its reasoning token count differed. Both responses had a one-token discrepancy, so only its opening is scored. Case 086 used its entire second budget on reasoning and received an 8,192-token request. Each opening comes from the original request, including cases with a later answer. The hosted response supplying each answer also supplies its full reasoning prefix.

## Run the comparison

From the repository root, build the native scorer using the same backend options as DwarfStar. Run the short and long manifests separately to size the KV cache for each group.

```sh
suite=gguf-tools/quality-testing/data/ergo-1.0-morph-fp4-20261202
model=gguf/Ergo-IQ2_XXS-Q2_K.gguf
gguf-tools/quality-testing/score_official "$model" "$suite/manifest-short.tsv" /tmp/ergo-short.tsv 8192 --ssd-streaming --rendered-prompt
gguf-tools/quality-testing/score_official "$model" "$suite/manifest-long.tsv" /tmp/ergo-long.tsv 32768 --ssd-streaming --rendered-prompt
```

The checked-in manifests, prefixes, continuations and log-probability slices work offline with the GGUF. The compressed JSONL archive retains every reference request's returned completion, provider, usage and finish reason. To reproduce the scorer inputs from the archive, run `python3 "$suite/render.py" /path/to/Ergo/tokenizer.json` with the Python `tokenizers` package installed. The checkpoint revision is recorded in `collection.json`.

The [release comparison](results/README.md) records the Metal, CUDA and ROCm results for this fixture.
