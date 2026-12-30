# Four-turn coding trials

The ledger fixture starts with a small Python inventory program. The prefix fixture uses DwarfStar's C transcript parser and its existing tests. The agent gets one new request at a time and keeps the same session through all four. The runner saves the source after each reply.

Run on an inference machine from a DwarfStar checkout with the Qwen4 GGUF in `gguf/`. Use a fresh directory outside the checkout for each trial. The agent runs shell commands under the test account. Pick an account and workspace suitable for executing model-generated code.

```sh
python3 tests/qwen4_agent_qa/campaign.py ledger q4 /tmp/ledger-trial --mode defaults
python3 tests/qwen4_agent_qa/campaign.py prefix q4 /tmp/prefix-trial --mode direct
```

The default settings trial uses the agent's own context and output limits. The high and direct modes use a 32,768-token context and allow 12,000 tokens per assistant response between tool calls. Direct adds `--nothink`. All three set the sampling seed to 44031. Each request gets up to 20 minutes in the stress runs and 45 minutes with the default settings.

Copy the snapshots to the grading machine and run the grader in a sandbox. Each grade includes the requirements of the previous turns. A failure appears in the JSON report and sets a nonzero exit status.

```sh
for stage in 1 2 3 4
do
    python3 tests/qwen4_agent_qa/grade.py /tmp/ledger-trial "$stage" ledger
done
```

Score the release phrase separately in the final visible reply. The original source and independent tests are available to the grader. The runner puts neither the grader nor its output in the fixture repository.

The separate post-run ledger check covers a conflicting ID, an overdraft and an exact replay at cutoffs 0, 1 and 999. We added these cases after the Spark trial exposed a partial-validation bug. The main grader keeps the original scores comparable.

```sh
python3 tests/qwen4_agent_qa/recheck_ledger.py /tmp/ledger-trial/stage4
```
