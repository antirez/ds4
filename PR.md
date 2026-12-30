# server: keep the KV cache across image turns

Fixes #1424.

After a session reads an image, `cached_tokens` drops to 0 and the next turn
re-prefills 130k-200k tokens. Two independent causes:

1. The request spells an image as `\036DS4_IMAGE_<24 hex>\037` (36 bytes); the
   checkpoint decodes it to `vision_start` + pads + `vision_end`. `memory-text`
   compares the two byte-for-byte, so it fails at the first image and stays
   dead for the rest of the session.
2. Exact DSML replay lived only in the checkpoint trailer. When the disk cache
   evicts the checkpoint, the id->DSML map goes with it and the next turn falls
   back to the canonical renderer, changing the prefix again.

This PR folds each recorded checkpoint image span to the same 36-byte marker
(zero nonce) during text rendering, so both sides have 36 bytes per image and
`memory-text` can compare them directly. Recorded spans keep adjacent bare-pad
images as separate markers. If a checkpoint has more images than the stack
buffer, refresh falls back to plain text instead of folding a partial prefix.

The suffix is validated in one pass: every marker must be a complete 36-byte
marker for the next request image after the folded prefix, in order. Unknown,
historical, duplicate, out-of-order, malformed and missing markers decline.
`build_live_prompt_suffix` splices those markers as vision spans.

The DSML map moves to `toolmap-<model>.bin` next to the checkpoints: append-only
records `u32 id_len, u32 dsml_len, id, dsml`. Loads resume from the last offset
and use a rax of the request's call ids; unchanged ids do not append again. A
torn tail is truncated back to the last complete record, so later appends stay
readable. Compaction rewrites the file when it passes the threshold.

Also: `ds4_token_text_fill` renders into a caller buffer instead of malloc per
token; `ds4_session_common_prefix` compares a full span with `memcmp` before the
binary search.

## Compared with #1221

#1221 keeps the checkpoint's expanded vision text and records each image's
rendered byte length during refresh by detokenizing every token in the image
span; the probe then skips those byte ranges. It caps the recorded images at
16 and only handles images already in the live prefix.

This PR folds the span to a fixed 36-byte marker and compares normalized text,
so it needs no per-image expansion length and no per-token detokenize in
refresh. It has no 16-image cap (up to `SERVER_MAX_IMAGES`) and handles new
images in the suffix with an ordered marker check. The case in #1221 (an image
inside the matched prefix) is covered here by the same path, and the additional
cases (multiple adjacent images, historical image plus new suffix image,
unknown / out-of-order / malformed markers) are covered by tests. This PR can
replace #1221.

## Reproducing

Two turns: first with an image, second replaying the assistant message
verbatim, reasoning included. The assistant message must be last; a trailing
user message drops the thinking block.

```sh
API=http://127.0.0.1:8000/v1/chat/completions
IMG=<base64 of a small png>

curl -s $API -d '{"model":"deepseek-v4.1-flash","max_tokens":256,
 "messages":[{"role":"user","content":[
   {"type":"text","text":"describe this image"},
   {"type":"image_url","image_url":{"url":"data:image/png;base64,'"$IMG"'"}}]}]}' > /tmp/r1.json

R=$(jq -r '.choices[0].message.reasoning_content' /tmp/r1.json)
C=$(jq -r '.choices[0].message.content' /tmp/r1.json)

curl -s $API -d "$(jq -cn --arg i "$IMG" --arg c "$C" --arg r "$R" '{
 "model":"deepseek-v4.1-flash","max_tokens":8,
 "messages":[
   {role:"user",content:[{type:"text",text:"describe this image"},
     {type:"image_url",image_url:{url:("data:image/png;base64,"+$i)}}]},
   {role:"assistant",content:$c,reasoning_content:$r}]}')" > /tmp/r2.json

jq '.usage.prompt_tokens_details.cached_tokens' /tmp/r2.json
```

## Tests

`make ds4_test -j8 && ./ds4_test --server` passes, and the server tests pass
under `-fsanitize=address,undefined`. The server tests cover the marker
validation boundaries, multi-image folding, torn-tail repair followed by a new
append, and duplicate-remember deduplication.

Live: 198k-token session with five images after restart. The first request
loads 23 records / 103 KB from the side file; following turns log
`memory-text probe ... match=1` and prefill 19-48 tokens.

| | before | after |
|---|---|---|
| side file restore (103 KB) | ~15 us | 1.5 us (`stat`) |
| 200k-token prefix compare | 54 us | 15 us |
| 750 KB text prefix compare | 201 us | 28 us |
| checkpoint refresh (200k tokens) | 169k malloc/free | none |

## Commits

Original:
1. `8c84a10` kvstore: render token text without a malloc per token
2. `4153fc3` session: locate the checkpoint prefix with memcmp
3. `d363708` kvstore: fold vision spans so image turns keep the KV cache
4. `bc4c4ee` server: persist exact DSML tool replay across checkpoint eviction

Added:
5. `80b591c` kvstore: fold vision spans from recorded image spans
6. `ae97c8b` server: validate suffix image markers in live continuations

The branch also has a merge commit bringing `main` up to date.
