# Qwen4-35B coding-agent QA

On December 5, 2026 we ran the native `ds4-agent` on Metal, CUDA and ROCm with the 60.86 GiB routed-Q4 GGUF and its BF16 n-grams on disk. I would use this model for coding with independent acceptance tests. It delivered working changes across a long series of tool calls. It can also finish with a green test suite of its own while leaving a user requirement broken. That happened on the Spark. On the Mac, one short task spent seven minutes inspecting a one-file repository without editing it.

## Four successive user requests

Each trial used one agent process, a fresh fixture repository and a private home directory. We gave the agent the next request only after it finished the previous one. We saved its source at that point and ran independent tests on another machine. The agent never received these test results.

The Python trial started from an inventory query. Successive requests added validated transfers, atomic batches with replay-safe IDs, historical reports and an audit command. The tests exercised the actual CLI, included 150 generated transfers, and checked that a failed batch left the existing file intact. The C trial started from DwarfStar's own transcript-prefix parser. The requests added quoting, a JSON Lines CLI, reading from a pipe, filtering and slicing by pairs of turns. The grader compiled the original upstream C tests and checked invalid input, UTF-8 and integer overflow. Both tasks planted a release phrase in the first conversation turn and asked for it in the final reply.

Each cell below counts the cumulative checks passing after that request. A stage passed only if all checks passed. For example, a missing command can still pass a test that expects the process to fail. The final column scores the phrase in the user-visible answer.

| Backend and task | Build and settings | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Phrase |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| M5 Max, Python | Original, high thinking | 13/13 | 19/22 | 23/31 | 24/33 | Missed |
| M5 Max, Python | Corrected tool messages, high thinking | 13/13 | 22/22 | 31/31 | 33/33 | Recalled |
| M5 Max, Python | Corrected agent, thinking off | 13/13 | 22/22 | 31/31 | 33/33 | Missed |
| M5 Max, Python | Corrected agent, stock settings | 13/13 | 22/22 | 31/31 | 33/33 | Recalled |
| DGX Spark, Python | Original, high thinking | 13/13 | 19/22 | 31/31 | 33/33 | Recalled |
| DGX Spark, Python | Corrected agent, thinking off | 13/13 | 22/22 | 30/31 | 32/33 | Missed |
| Gorgon Halo, C | Original, high thinking | 14/14 | 18/18 at timeout | — | — | — |
| Gorgon Halo, C | Corrected agent, thinking off | 14/14 | 18/18 | 23/23 | 34/34 | Recalled |

The starting build was `0e3a946b`. The matched high-thinking Metal repeat used `a1640487`. The corrected agent used `139a937e`. All runs used seed 44031 and ordinary sampling with MTP off. The stress runs had a 32,768-token context, allowed 12,000 tokens per assistant response between tool calls, and had a 20-minute watchdog per request. The stock run used the agent's 100,000-token context and 50,000-token allowance, with a 45-minute watchdog per request. These are individual trajectories. A tool call, its result and subsequent sampling can take the rest of a session in a different direction. The ROCm original also ran with a different thinking setting from its corrected repeat.

On Metal the original agent exhausted its reply allowance three times. Its final program lacked the batch, history and audit commands. The matched repeat worked through 119 generation rounds and six context compactions in 31 minutes. It finished all four requests and recalled the phrase. The corrected C run on ROCm took 129 rounds and 33.5 minutes. The original C run reached the watchdog on the second request. A snapshot of its files already passed all 18 checks at that stage.

At the stock settings on Metal, the agent finished the four requests in 22 minutes 17 seconds and 93 generation rounds. It compacted an 85,470-token history to 19,161 tokens during the session, passed every original stage check and gave the first turn’s release phrase in its final reply.

On Spark with thinking off, `stockctl.py at LEDGER 0` printed `{}` and exited successfully when two later transfers reused the same ID with different amounts. The user had explicitly required validation of the whole file, regardless of the report cutoff. The bug survived the fourth request and the agent's own tests. We gave a fresh agent the three offending JSON records and the expected CLI behavior. In 3 minutes 53 seconds it fixed the bug and added tests. The resulting program passed all 33 original checks and all nine subsequent cutoff checks. Its own revised suite failed seven of 102 tests when run against the original implementation and passed all 102 against the fix.

In an earlier repair trial we described the issue incorrectly as an overdraft. The starting program already rejected that input. The agent modified the code anyway, left the conflicting-ID bug in place and introduced a failure on valid replays. The successful repair above started again from the original files.

After finding the Spark bug, we added nine checks crossing three ledger conditions with cutoffs 0, 1 and 999. The matched high-thinking Metal program passed all nine. The direct Metal program had passed all 33 original checks but failed two of the nine additions. It accepted a later overdraft when asked for cutoff zero or one. The direct Spark program failed the three conflicting-ID cases and passed the other six. The stock-settings Metal program also passed seven of nine, missing the same two overdrafts.

The two direct-mode Python runs both missed the phrase. On Metal it appeared in the first automatic summary and disappeared from the next two. On Spark all three summaries preserved the phrase and the final reply still omitted it. Remembering an instruction and carrying it out are separate failure modes here.

## Short coding tasks and reasoning

On the M5 Max we gave both weights two small repairs at seeds 17 and 47. The first fixed TTL and LRU behavior and was checked against 600 generated cache operations. The second implemented JSON Merge Patch and was checked against 200 generated examples plus input aliasing and deletion cases. Each run had a fresh repository, 16,384 tokens of context, a 3,500-token reply allowance, thinking off, temperature 0.7, top-p 0.95 and a seven-minute watchdog.

On the starting agent Q4 completed four of four trials. BF16 completed both cache trials and stopped after promising to inspect the repository on both merge-patch trials. We repeated the harder merge-patch task on the corrected agent. At seed 47 both weights passed all nine checks. At seed 17 BF16 generated EOS after 13 tokens and made no tool call. Q4 made 449 tool-call rounds, eventually repeating the same file listing, until the watchdog stopped it. Neither seed-17 run edited the implementation. These trials expose variation across seeds and agent versions. They give little basis for ranking the weights by coding ability.

We reran the Q4 merge-patch task on the M5 Max at `1f2b2173` with Qwen's non-thinking defaults and the same seeds, prompt and limits. Seed 17 finished in 74 seconds after eight tool rounds. It passed all nine independent checks and all 47 tests it wrote. Seed 47 also passed all nine checks and its 39 tests, but it was still generating when the seven-minute watchdog stopped it after 19 tool rounds. Only seed 17 finished the interaction within the allotted time.

On Spark we also ran the repository's hard-smoke panel, six MMLU-Pro questions and one LiveBench logic puzzle, with greedy decoding and a 16,384-token context. Q4 and BF16 each passed six of seven with a 4,096-token answer limit. Q4 ran out of tokens on MMLU-Pro 10567, and BF16 ran out on the logic puzzle. We repeated just those two unfinished answers with a 12,000-token allowance. Both passed.

## Fixed-text comparison of the weights

On ROCm we fed both models exactly the same text and recorded the probability assigned to each actual next token. Each excerpt contributed 256 predictions and used the same prefix for both weights. Perplexity is the exponential of average negative log probability. Lower means the model assigned the reference text more probability.

| Source | Prefix tokens | Q4 perplexity | BF16 perplexity | Same top token |
| --- | ---: | ---: | ---: | ---: |
| Transcript parser in C | 128 | 1.3823 | 1.3705 | 98.44% |
| Python download-test manifest | 512 | 11.9824 | 11.9095 | 46.09% |
| Project README | 768 | 8.0226 | 8.2315 | 93.36% |
| Coding agent in C | 4,096 | 1.5910 | 1.5930 | 98.83% |
| All 1,024 predictions | | 3.8131 | 3.8249 | 84.18% |

The Python excerpt falls inside a table of file sizes and hexadecimal checksums. The two models often preferred different digits there. Both gave the reference text very similar average probabilities over this panel. These four windows cover a small amount of project-specific text.

## What changed in the agent

The original Qwen agent wrapped text tool results in the older pseudo-user format and omitted the newline between a generated assistant turn and the next ChatML message. The corrected implementation uses the model's native tool role and message boundary. A token-level test failed on the old implementation and passed after the change. The matched Metal trace had 114 tool headers and no missing newlines.

The history and compaction code now recognizes the model's real role-token sequences. It keeps whole tool exchanges when possible and gives a clipped oversized message a valid role. A configured generation limit now produces a visible diagnostic. With a one-token allowance the live CLI emitted the diagnostic, and with room for an ordinary completed answer it did not.

We also tested a real terminal session. The agent edited a Python module, received a checksum algorithm and release tag, read 385 unrelated archive entries, then made another edit. Neither the checksum nor the tag was in the saved source. We restored copies of the same 14,381-token, 444,858,584-byte KV checkpoint in fresh processes. Plain restore and manual compaction both preserved the original API, the correct checksum on all five independent test vectors, and the exact tag. The original build displayed “no user history” after restoring this occupied session. The corrected build displayed the conversation. Manual compaction retained 4,197 tokens on the original build and 1,929 on the corrected build.

Both GGUFs matched all 5,025 official user-payload token IDs across 12 cases, including indentation, CRLF, multilingual text, emoji, literal role and tool markers, and 4,840 tokens of Python. The exact disk n-gram tests exercised successful, truncated and invalid reads. Commit `210a814a` corrected the type of the read-progress counter. On each development machine, the previous and rebuilt executables returned identical values for all 248,320 next-token scores on a coding prompt. The agent unit suite passed on all three platforms.

## Optional speculative generation

We compared ordinary and MTP greedy generation on a short coding task and a prose explanation, allowing 160 new tokens each. On the M5 Max and Spark both continuations matched byte for byte with MTP on and off. On Gorgon Halo the coding continuation matched and the prose continuation diverged. Both modes reproduced their respective ROCm outputs on repeat runs.

On ROCm the first prose difference was generated token 92. One output said “can shift” and the other said “shifts”. Both were coherent. We fed the same preceding 91 token IDs to the target model. One-token evaluation with and without the MTP weights gave identical scores. Feeding the tokens to the ordinary model in the same groups that MTP had accepted reproduced the changed top token, without using any draft predictions.

We compared all eight selected experts at each of the 91 positions and 40 trunk layers. The first change was at context position 114, layer 17. Experts 23 and 253 were separated by about 0.0000024 in the one-token calculation. Grouping the tokens reversed their order at the eighth slot. Across the comparison, 43 of 3,640 expert sets differed. At the final position, the different calculations selected different words. This is a reproducible case where changing the size of the target-model calculation changes a greedy continuation.

The multi-turn fixtures and independent grader are included with the project. [Run the coding trials](../tests/qwen4_agent_qa/README.md)
