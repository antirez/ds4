# Clef-2 on the Qwen4 Metal graph

This optional, loopback-only server uses the DS4 Qwen4-35B Metal graph for one
independent prefill per request. The decision and extraction heads share that
backbone. It is separate from ds4-server and does not generate text. The heads
run on the CPU using PyTorch for the original decision head and NumPy for the
pointer. Python never loads another language model.

Use Apple Silicon, Python 3.11 or later, and enough disk for both the original
checkpoint and a 105.91 GiB BF16 GGUF. A 128 GiB M5 Max was used for the
real-model checks. The tokenizer, joint head and GGUF must be from the same
Cloudflare/clef-2 checkpoint. A normal Qwen4 chat GGUF or a quantized file
cannot be substituted. Do not run another large model while testing.

## Build and run

Run these commands from the source root. The model downloads are separate
from this repository. No checkpoint Python code is executed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r clef/requirements.txt
make clef/libds4-clef.dylib
hf download Cloudflare/clef-2 --revision 0fe0dd34811ce7402715d7f37ea48ae3147394df --local-dir weights/clef-2
hf download audreyt/clef-2-pointer clef-pointer-v2-50k.npz --revision ef429083eb5f81d6401a4e9ecb6a21b18d72b414 --local-dir weights
printf '%s  %s\n' 377c550a2327c8d723eef3076d09dab9dd51ae63804bf9975ea2f3f39d58e3b1 weights/clef-pointer-v2-50k.npz | shasum -a 256 -c -
python gguf-tools/clef_2_bf16.py weights/clef-2 weights/clef-2.gguf
python -m clef.serve --model weights/clef-2.gguf --checkpoint weights/clef-2 --pointer-head weights/clef-pointer-v2-50k.npz --port 8081
```

Omit the converter's output argument for a header preflight. Conversion
streams tensor data into a new file, preserves the native n-gram table layout
and appends the vision tower. The decision head and tokenizer remain separate.
Omit --pointer-head to run decisions alone. The server loads only the plain
pointer-v2 format, including the [50K release](https://huggingface.co/audreyt/clef-2-pointer/tree/ef429083eb5f81d6401a4e9ecb6a21b18d72b414).

## Requests

Send JSON with Content-Type: application/json. One HTTP worker owns the Metal
session. GET /health reports readiness. GET /v1/models advertises vision and,
when enabled, the loaded extraction format. The default context limit is 16,384
tokens, including schema and image placeholders. The HTTP body limit is 16 MiB.

```sh
curl http://127.0.0.1:8081/v1/systemone -H 'Content-Type: application/json' -d '{
  "state":"Invoice A17 was paid in full on Monday.",
  "questions":{"paid":{"type":"noul","instructions":"Was the invoice paid?"}}
}'
curl http://127.0.0.1:8081/v1/clairic -H 'Content-Type: application/json' -d '{
  "state":"The workshop took place on 12 May 2026.",
  "fields":{"day":{"type":"date","instructions":"When was the workshop?"}}
}'
```

Decisions take 1–32 questions and an optional images array of up to four
base64 PNG, JPEG or WebP data URLs. Images go through the model's native
vision tower in the supplied order. Types are noul (yes probability), choice
(2–255 labels mapped to descriptions) and score (2–10 ordered descriptions;
expected zero-based index). These use the normalized final hidden states and
only the lexical rows referenced by the options. Only debias=none is supported.

Extraction (also POST /v1/extract) supports 1–32 literal text, number, date and
time fields. The source token count times the field count cannot exceed 32,768.
Each field may include instructions and null_threshold. A non-null text value
includes span; typed values include source_span. Both are half-open intervals
in Unicode code points. Source text is required. No OCR, relative dates,
arithmetic, list or forecast support. The pointer can abstain or select the
wrong occurrence of repeated words. Its confidence is not a proof of correctness.

The prefill keeps four query positions per field for each of ten full-attention
layers. After the command batch completes, the readout takes scaled dot products
against the source key cache before softmax. No full attention matrix is stored.
The default decoder does not allocate the Clef buffers.

## Checks

```sh
python -m unittest clef.test_serve
python -m clef.test_live --port 8081
```

The first command uses a synthetic in-memory head and no model. The second
expects the 50K server above. It exercises both routes, including negative
controls and source offsets. Run the normal DS4 regression tests separately as
described in [CONTRIBUTING.md](../CONTRIBUTING.md).

The adapted decision and pointer head code under clef/ is covered by the
Apache-2.0 license included there. See the file headers for attribution.
