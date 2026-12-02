# Ergo hosted-continuation results

DwarfStar ran the full Ergo IQ2_XXS/Q2_K GGUF from local SSD on the Italian M5 Max, DGX Spark 2 and Strix Halo. The production executables used commit `7daf9b60`. These results add a hosted reference to the independent Hugging Face checkpoint and GGUF comparisons documented in the project README.

| Prompts | Cases | Opening tokens | Opening PPL | Answer tokens | GGUF answer PPL | Hosted answer PPL | Same first-choice answer token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 100 | 2,400 | 1.814 | 2,303 | 1.315 | 1.041 | 2148/2303 (93.3%) |
| Long | 12 | 288 | 1.669 | 288 | 1.127 | 1.031 | 281/288 (97.6%) |
| All | 112 | 2,688 | 1.798 | 2,591 | 1.292 | 1.040 | 2429/2591 (93.7%) |

Each target token was scored after feeding the exact preceding reference text. The GGUF assigned the sampled answer tokens an average of 0.218 extra nats of negative log probability over the hosted Morph FP4 model. The two distributions shared 9901/12954 (76.4%) of the mapped hosted top-five entries. The scorer mapped 12,954 of 12,955 hosted alternatives to GGUF tokens.

The opening measures how well the GGUF predicts the start of hosted reasoning directly from the user prompt. The answer measures how well it predicts visible text when given the reasoning that led to that answer. Top-choice agreement compares the two distributions at each teacher-forced position. A free-running completion can diverge after its first different choice.

## Shared hardware checks

All three backends scored cases 000, 003 and 100. Case 100 has a 2,191-token original prompt. Other cases were split across the machines. The pooled table counts each slice once, using Metal for these shared cases. The following comparison uses identical slices on every backend.

| Backend | Opening PPL | GGUF answer PPL | Same first-choice answer token |
| --- | ---: | ---: | ---: |
| Metal | 1.423 | 1.201 | 70/72 (97.2%) |
| CUDA | 1.415 | 1.217 | 70/72 (97.2%) |
| ROCm | 1.443 | 1.195 | 70/72 (97.2%) |

The per-backend TSV files retain all measured rows, including repeated cases. The summary JSON records the token-weighted aggregates, the allocated context size for each run and the order in which the scorer processed each slice.

The [fixture instructions](../README.md) include the offline scoring commands and the hosted prompt and answer selection rules.

## Tokenizer and chat-template parity

The native tokenizer matched Amazon on 1,141,172 token IDs across 267,074 inputs, including every vocabulary entry, all hosted target and prefix files, and the complete returned reasoning and answer texts. All 262,144 decoded vocabulary pieces passed. The audit also checked UTF-8 byte fallback assembled across token boundaries.

The stock CLI passed the full-vocabulary test, and 18 native OpenAI chat requests reproduced the checkpoint template and token IDs, including tool calls, reordered tool results, Unicode, custom system messages and the default open reasoning block. The release includes regressions for literal markers from other models, empty system messages and split UTF-8 streaming. Text interfaces reject embedded NULs before they can truncate the prompt.

Case 065 had 92 and 167 reasoning tokens according to both the native and Amazon tokenizers. The provider reported 91 and 166 for the same returned text. Its visible answer was excluded from probability comparisons.

The final code at `70570674` passed the CLI, server, GPU kernel and reference-session tests on both M5 Max machines, both DGX Sparks, Strix Halo and Gorgon Halo. On the three machines with the full GGUF, the production CLI matched the reference vectors for every vocabulary entry and 60 chat inputs per backend. Each backend repeated the same four hosted slices on the final build. All reported score fields matched its original 96-token result exactly. The [release checks](release-checks.json) record the counts.

## Free generation

The production chat server also generated three answers from scratch with greedy decoding, its default reasoning mode and SSD streaming. Metal answered `437` for 19 × 23. ROCm answered `Lisbon` for the capital of Portugal. On CUDA, the 2,191-token archive prompt asked for the owner and bin of three records. The answer gave all three pairs in the requested order (R323/629, R912/785 and R770/468). All three responses produced reasoning and stopped normally. The [server results](free-generation.json) include the complete visible answers and token counts.
