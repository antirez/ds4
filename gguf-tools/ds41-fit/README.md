# Two-bit trellis quantization

For a two-bit file on one GPU use `ds41f-tq2`, `mistral5-nano-tq2`
or `mistral5-flash-tq2` with `./download_model.sh`. Update and rebuild
DwarfStar first. The normal Metal, CUDA and ROCm builds read these files
directly. The GGUF uses two DwarfStar tensor types, TQ2 (128) and TQ2_5
(129). File sizes and tensor offsets are identical to the older two-bit
versions. For DeepSeek tensor parallelism use `ds41f-tq2` on two Macs and
`ds41f-q2` on two Sparks.

The GPU unpacks each group inside the matrix product. CUDA and ROCm use
half inputs and float accumulators for large batches. Use `--quality` to
keep those products in float as well. The one-token path already does
that. To check the lookup tables, a mixed CPU row and GPU execution on
your machine, run the following tests.

```sh
make test-deepseek41-gguf
python3 gguf-tools/ds41-fit/check.py
# With the GPU build and ds4-server available
make test-mistral5
```

## What changes

In each gate or up matrix, one weight takes two bits. To read a value the GPU
uses its symbol and the two immediately preceding symbols to select one of
64 levels. Every 16 weights the history starts over, so decoding never needs
a neighboring tile. To encode, keep the cheapest prefix ending in each of
the 16 possible pairs. After the last value the winning path is a 32-bit
integer. The levels were fitted by alternating path assignment and centroid
updates on synthetic Gaussian samples. They live in the decoder.

The down projection alternates four and eight choices per weight. The first
13 symbols take 32 bits and the last three take eight. This lets a decoder
read one 16-weight sequence from five bytes. Two half-precision scales give
each half of the block its own range.

| 256 weights | Original packing | Trellis packing | Size |
| --- | --- | --- | ---: |
| Gate and up | IQ2_XXS | 16 × 4 bytes + one half | 66 B |
| Down | Q2_K | 16 × 5 bytes + two halves | 84 B |

A path minimizes squared error weighted by how strongly a channel is used.
The final scale matches the weighted energy of the native projection's
weights. In mixed mode the encoder compares the candidate with the existing
block and keeps the lower-error one. The sign of the first scale selects the
decoder. This works here because the two original quantizers produce
nonnegative scales. The marker costs no space. Never write these
blocks under an ordinary IQ2_XXS or Q2_K type number.

Liu Liu's [LLM & Quantization](https://x.com/liuliu/status/2135233272477331671)
prompted these tests. This is an independent, short-sequence design.
The public [FTQ library](https://github.com/lifeiteng/FTQ) was tested
separately. No FTQ code or tables are linked here.

## Build a standalone file

The encoder runs on Apple Silicon. In the commands below `MX` and `Q2`
are the original MXFP4 and **IQ2_XXS / Q2_K** GGUFs of the same model.
The encoder clones Q2, then replaces the routed expert data and the type
numbers. Pick a new name for `OUT`. On APFS, put it on the same volume
as Q2 to share the unchanged pages. The output is a regular, independent
GGUF. The input files are never opened for writing.

For DeepSeek V4.1 Flash 1214 use the `mixed` directory produced below.
It must contain the 40 pairs of `.imp` and `.down` files for this checkpoint.

```sh
lab=gguf-tools/ds41-fit
python3 "$lab/pack.py" "$MX" "$Q2" "$OUT" --fit mixed
python3 "$lab/check.py" --files "$Q2" "$OUT"
./ds4 -m "$OUT" --ssd-streaming -p "How does a hash table work?"
```

For Mistral 5 Nano or Flash collect a fresh trace on the corresponding
MXFP4 model. We used about 6,000 tokens of text and C code. The following
example uses SSD streaming for Flash. On a 128 GB Mac you can omit
`--ssd-streaming` for Nano.

```sh
lab=gguf-tools/ds41-fit
mkdir calibration-m5
DS4_M5_CALIBRATE_DIR=calibration-m5 ./ds4 -m "$MX" --ssd-streaming \
    --ctx 16384 --prefill-chunk 2048 --raw --prompt-file sample.txt -n 1
python3 "$lab/pack.py" "$MX" "$Q2" "$OUT" --calibration-dir calibration-m5
python3 "$lab/check.py" --files "$Q2" "$OUT"
```

On Mistral the input to the experts is dominated by a few directions.
The first attempt at Nano lowered weight error but raised log perplexity
on a Redis sample from 0.601 to 0.818. We use the four principal directions
from the [existing Mistral calibration](../../docs/MISTRAL5.md#calibrating-the-two-bit-files).
For each up row the encoder tries changing one symbol at a time, charging
extra for errors along those directions. A symbol changes at most three
weights. If the old row still scores better we restore it. The predictor
is included, but ordinary prefill supplies no trace for it, so its blocks
use the weight-only comparison.

## Results before adjusting the scales

These tests compare the old two-bit files with the output of `pack.py`.
For the extra step used in the downloads see [the scale tests](#what-held-up-on-new-text).

On DeepSeek we scored 46,080 next tokens from 24 held-out passages of
English, Italian, Redis C, Tcl, documentation and Python. Each run packed
eight 2,048-token passages in one context. We skipped the first 128
targets of each passage. Log perplexity is the mean negative log probability
in natural units. Agreement counts how often the top token matched MXFP4.
The KL column uses the entire vocabulary, from MXFP4 to the two-bit model.

| DeepSeek V4.1 Flash 1214 | Log perplexity | Perplexity | Agreement | KL |
| --- | ---: | ---: | ---: | ---: |
| MXFP4 | 0.87959 | 2.4099 | 100% | 0 |
| IQ2_XXS / Q2_K | 1.04630 | 2.8471 | 86.44% | 0.19293 |
| TQ2 / TQ2_5 | 1.01338 | 2.7549 | 87.40% | 0.16470 |

Log perplexity improved on 21 of the 24 passages. The same byte count
includes both disk-only Engram tables. They are unchanged. We did not
use any space saved outside the routed experts.

We also replayed 13 saved DeepSeek API continuations with the original
token IDs, including a 23,454-token prompt. Across 4,244 targets the gain
was much smaller. Log perplexity went from 0.17236 to 0.16899, with
7 of 13 continuations improving. On the 694 targets from short prompts
it actually got worse, from 0.13073 to 0.14321.

For Mistral we scored nine saved provider continuations per model.
The agreement column again compares predictions with our MXFP4 GGUF,
at the same positions. These small samples are useful for catching
regressions. They don't measure the ability to solve a task.

| Mistral 5 | Targets | Log perplexity, Q2 → TQ | Agreement, Q2 → TQ |
| --- | ---: | ---: | ---: |
| Nano | 844 | 0.4662 → 0.4374 | 89.45% → 91.11% |
| Flash | 759 | 0.3743 → 0.3630 | 94.60% → 95.52% |

We repeated the comparison on the six English and six Italian passages
from the DeepSeek test, using the Mistral tokenizer. Each passage starts
with an empty context. We skipped 32 tokens and scored up to 2,016 more.
Both models improved on every passage.

| Mistral 5 | Text | Targets | Log perplexity, Q2 → TQ | Agreement, Q2 → TQ |
| --- | --- | ---: | ---: | ---: |
| Nano | English | 12,096 | 2.2183 → 2.1382 | 82.71% → 86.58% |
| Nano | Italian | 10,439 | 3.0699 → 2.9921 | 74.81% → 78.54% |
| Flash | English | 12,096 | 1.8773 → 1.8419 | 83.33% → 85.46% |
| Flash | Italian | 10,439 | 2.6852 → 2.6094 | 75.08% → 79.09% |

To check speed, run `ds4-bench` separately on each file with the same
prompt and cache budget. Use `--teacher-forced-decode` to feed both
models the same continuation. For instance, for DeepSeek on a 128 GB Mac,

```sh
for model in "$Q2" "$OUT"; do
    ./ds4-bench -m "$model" --ctx-alloc 16384 --prefill-chunk 8192 \
        --ctx-start 2048 --ctx-max 2048 --gen-tokens 96 \
        --ssd-streaming --ssd-streaming-cold --ssd-streaming-cache-experts 64GB \
        --prompt-file ds4_cli.c
done
```

## Prepare calibration and try a change without writing a GGUF

The original Metal experiment on the 1214 checkpoint encodes the experts
while loading each layer. It costs a second set of SSD reads and the
encoding time. Use the finished GGUF for speed tests.

Use an M5 Max, Python with NumPy and PyTorch with MPS, and both GGUFs from
the same revision. Start in the repository root. Set `MX` and `Q2` to
the two file names. For the down test, `IMATRIX` is the importance file
from the Q2 build. The simpler gate and up test needs no such file.

An input `name.ids` contains a token count and that many decimal token IDs,
separated by whitespace. Use multiples of 2,048 up to 32,768. A stream is
one causal context. A matching `name.json` contains ranges of **target**
positions, zero-based with an exclusive end. For example,
`[["a",128,2048],["b",2176,4096]]` skips the first 128 predictions of each
passage and retains the preceding context. For independent documents use
separate runs. A target at position i is scored using logits from i−1.

```sh
lab=gguf-tools/ds41-fit
make -j5 -f "$lab/lab.mk" ds41-fit
mkdir -p calibration out/test.mx out/test.q2 out/test.new
LAB_ONLY_ACT=1 ./ds41-fit "$MX" cal.ids calibration

# Gate and up only
python3 "$lab/prepare.py" "$MX" "$Q2" table --calibration calibration

# Or use a fresh directory for the mixed, all-projection experiment
python3 "$lab/prepare.py" "$MX" "$Q2" mixed --calibration calibration \
    --mixed --imatrix "$IMATRIX"
python3 "$lab/check_codec.py" "$MX" "$Q2" mixed

./ds41-fit "$MX" test.ids out/test.mx
./ds41-fit "$Q2" test.ids out/test.q2
LAB_NATIVE="$MX" LAB_TABLE=mixed ./ds41-fit "$Q2" test.ids out/test.new
python3 "$lab/score.py" test out/test.mx out/test.q2
python3 "$lab/score.py" test out/test.mx out/test.new
python3 "$lab/paired.py" q2 new test --sets . --details
```

Set `LAB_TABLE=table` to run the gate and up test instead. For a control
that uses the same shader path but leaves the weights unchanged, also pass
`LAB_END=0`. Keep calibration and scoring inputs separate.

The last-position scores are checked against the normal output head. At
16,384 tokens, allow 7.9 GiB per logits file and about 12.5 GiB for captured
activations. Once scored, only `stats.npz` is needed for paired comparisons.
KL is in nats, in the direction MXFP4 to candidate, over all 129,280 tokens.
Top-1 agreement uses the MXFP4 prediction. Accuracy uses the observed token.
The paired bootstrap resamples passages. Passages in a packed stream share
context, so intervals are descriptive.

## Adjusting the scales after quantization

Liu Liu suggested trying a second pass over the scales with real inputs.
The question is how much of the error we can remove once all the two-bit
codes are fixed. Here we adjust only the routed experts' down projections.
The lab reads the TQ file and changes the existing half-precision scales in
the SSD read buffers. This includes rounding back to half. The GGUF stays
untouched, and a normal build of DwarfStar ignores these settings.

For each layer we save the inputs, expert IDs and routing weights from
MXFP4. We run both sets of experts on those same inputs. We fit on the
first seven eighths of the trace and reserve the rest to choose step
sizes and stopping points. Keep the text used to measure perplexity out
of both. During scoring each model chooses its own experts as usual.

* `layer` fits one number for the whole layer. If the routed outputs
  are x for TQ and y for MXFP4, the multiplier is sum(x·y) / sum(x·x).
* `expert` fits one number per expert. We solve for them together since
  the model adds their outputs. We give the layer estimate the weight
  of 32 observations so that rare experts stay close to it.
* The gradient experiment has two versions. `grad` starts with the expert
  fit and learns one multiplier per output row with up to 12 Adam steps.
  `block` starts from the original TQ file and takes a single step in the
  direction given by the sign of each scale gradient. We try sizes from
  0.1% to 6.4%, including the option to leave the layer alone. For TQ2_5
  there is a separate step for each 128 weights. For retained Q2_K blocks
  the gain and offset move together. Add `--block-fraction 0.5` to take
  half the selected step.

The first two fits compare the sums directly. For the gradient experiment
we measure the error where it enters the residual streams. On DeepSeek
this weights each token by the sum of the squares of its four output
coefficients. On Mistral we differentiate through RMS normalization and
the projection that follows it. A common multiplier mostly cancels in
this normalization. This is a scale-only experiment. [CoreQ](https://github.com/seohyeon-cha/CoreQ)
also addresses changes in the inputs from earlier layers and uses its
own rounding algorithm.

### Running the experiment

Use the Metal lab build on a single Mac. The fitter needs NumPy and
PyTorch with `torch.mps.compile_shader`. Set `MX` and `TQ` to matching
MXFP4 and TQ2/TQ2_5 files. Use fresh directories for each model and each
calibration text. The block directions alone can take over a GiB.

```sh
lab=gguf-tools/ds41-fit
make -j5 -f "$lab/lab.mk" ds41-fit ds41-trace
python3 "$lab/check_scales.py"
mkdir -p trace out/mx out/plain out/layer
```

For DeepSeek use ID files as described above.

```sh
LAB_ONLY_ACT=1 ./ds41-fit "$MX" cal.ids trace
python3 "$lab/scales.py" "$MX" "$TQ" trace fits --modes layer expert grad block
LAB_COMPACT=1 ./ds41-fit "$MX" test.ids out/mx
LAB_COMPACT=1 ./ds41-fit "$TQ" test.ids out/plain
LAB_COMPACT=1 LAB_SCALES=fits/layer ./ds41-fit "$TQ" test.ids out/layer
python3 "$lab/score.py" --compact test out/mx out/plain
python3 "$lab/score.py" --compact test out/mx out/layer
```

For Mistral Nano or Flash use plain text. The first-token test can
score a sequence of up to 4,096 tokens. This example skips the first
32 tokens. We used passages of at most 2,048 tokens.

```sh
LAB_ACT=1 DS4_M5_CALIBRATE_DIR=trace ./ds41-trace -m "$MX" --ssd-streaming \
    --ctx 32768 --prefill-chunk 2048 --raw --prompt-file calibration.txt -n 1
python3 "$lab/scales.py" "$MX" "$TQ" trace fits --modes layer expert grad block
score_mistral() {
    LAB_COMPACT=1 LAB_OUT="$2" ./ds41-trace -m "$1" --first-token-test \
        --ssd-streaming --ssd-streaming-cache-experts 64GB --ctx 8192 \
        --raw --prompt-file test.txt
}
score_mistral "$MX" out/mx
score_mistral "$TQ" out/plain
LAB_SCALES=fits/layer score_mistral "$TQ" out/layer
python3 "$lab/score.py" --compact --skip 32 out/mx out/plain
python3 "$lab/score.py" --compact --skip 32 out/mx out/layer
```

Substitute `expert`, `grad` or `block` for `layer` to score the other
fits. Without `--modes` only the layer fit runs. The `replay` column checks
the reconstructed MXFP4 sum against the first eight saved rows. The
compact score file keeps the target ID, the top prediction and the loss
of the target for each position. This is enough for log perplexity and
top-1 agreement. To measure KL use the full DeepSeek logits instead.

### Saving a fit

The downloads include the fitted scales. No calibration files or special
flags are needed to run them. We chose the layer fit on DeepSeek and Mistral
Flash, and `--modes block --block-fraction 0.5` on Nano. This choice favors
the average across languages and code. See the trade-off on Flash below.

To save your own fit, start from the output of `pack.py`. Run
`check.py --files` **before** fitting because it checks the original Q2_K
blocks byte for byte. Set `TQ` to that file and give the output a new name.

```sh
python3 "$lab/bake.py" "$TQ" fits/layer "$FINAL"
```

For the Nano recipe use `fits/block`. This writes a full copy, changing only
the two scales of each routed down-projection block. The encoder uses the same
rounding as `LAB_SCALES`. The separate Mistral predictor stays untouched.
Run the same scoring command on the result with `LAB_SCALES` unset. Applying
a fit a second time would change the scales again.

### What held up on new text

We tried the layer and expert fits first. Then we tried fitting rows
and blocks. The latter two made the individual DeepSeek layers more
accurate on calibration data but both hurt the final predictions. On
the same 46,080 targets used above, the layer fit brought log perplexity
from 1.01338 to 1.00783. The expert fit reached 1.00888. Fitting rows
gave 1.01489 and fitting blocks gave 1.02108.

For the Mistrals we also tried changing the calibration text. A mixture
of English, Italian and code helped Nano. We used 12,203 tokens and
halved the update selected for each layer. We tried the same recipe on
Flash. Here is the last check, on twelve separate passages we kept out
of the comparison until we had picked these settings. We included the
layer fit on both Mistrals as a further comparison.

| Model | Adjustment | Log perplexity before → after | MXFP4 agreement before → after |
| --- | --- | ---: | ---: |
| DeepSeek V4.1 Flash | Layer | 1.00916 → 1.00608 | 90.712% → 90.890% |
| Mistral 5 Nano | Layer | 2.04095 → 2.04089 | 83.329% → 83.342% |
| Mistral 5 Nano | Block, half step | 2.04095 → 2.03789 | 83.329% → 83.383% |
| Mistral 5 Flash | Layer | 1.35747 → 1.35601 | 86.566% → 86.694% |
| Mistral 5 Flash | Block, half step | 1.35747 → 1.36000 | 86.566% → 86.334% |

There are four passages each of English, Italian and source code.
DeepSeek scored 23,040 targets in one packed context, skipping 128
tokens per passage. Each Mistral scored 24,192 in separate contexts,
skipping 32. The models have different tokenizers.

The gains are small. Nano's half step reduced log perplexity on ten
of the twelve passages but gave just 13 more matches with MXFP4.
Across all three sets, DeepSeek gained the most on Italian and lost a
little on English. On Mistral Flash the layer fit helped prose but
raised log perplexity on code and on the saved provider continuations.
These comparisons start from the unadjusted trellis files.
