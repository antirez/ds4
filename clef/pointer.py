# SPDX-License-Identifier: Apache-2.0
"""Extractive Clef pointer-v2 readout (NumPy inference).

Adapted for the DS4 Metal readout from the Apache-2.0 Splash implementation
(``server/clef_pointer.py`` and ``server/clef_joint.py``). The unit
segmentation, feature construction, joint span/absent scoring, typed-literal
intervals, normalization, and answer schemas are preserved exactly; no
Splash code is imported.

The engine supplies the pre-softmax attention affinities directly::

    engine.clef_pointer_scores(ids, spans) -> np.ndarray

``ids`` is the full token id list for one prefill. ``spans[0]`` is
``[source_begin, source_end]``; each subsequent span is the four ordered
query positions ``[a, b)`` (``b - a == 4``) for one field, in sorted field
order. The result must be a finite float32 array of shape
``[160, fields, 4, source_tokens]``: layer-major over the ten full-attention
layers 3, 7, ..., 39 (zero-based) with 16 query heads per layer, then field,
then the field's four query positions, then source token. Each affinity is
``Q . K / 16`` captured after per-head RMS normalization and rotary
embedding, exactly as passed to SDPA before softmax, with each KV head
repeated across its GQA query group.

Only plain pointer-v2 heads are supported (the 50K, 10K, and distilled
heads share this schema). Version-1 heads and hidden-state projection
(transfer) heads are refused.
"""
from __future__ import annotations

import importlib
import math
import operator
import os
import re
from datetime import date
from itertools import pairwise
from time import strptime
from typing import Any, ClassVar

import numpy as np

__all__ = [
    "KINDS",
    "WIDTH",
    "ClefPointer",
    "answers",
    "features",
    "intervals",
    "joint",
    "normalize",
]

WIDTH = 32  # maximum span length in source units, as trained
TAPS = 4  # query positions per field (the trailing '\nAnswer: "' tokens)
HEADS_PER_LAYER = 16
FULL_ATTENTION_LAYERS = tuple(range(3, 40, 4))  # zero-based 3, 7, ..., 39
FEATURE_ROWS = len(FULL_ATTENTION_LAYERS) * HEADS_PER_LAYER  # 160
UNIT_FEATURES = FEATURE_ROWS * TAPS  # 640 affinities per (field, unit)
MAX_FIELDS = 32
MAX_CONTEXT_TOKENS = 16384
MAX_SOURCE_TOKEN_FIELDS = 32768
KINDS = ("text", "number", "date", "time")

_PREFIX = (
    "Read the source. Copy the shortest exact answer for each question, "
    "or NONE if missing.\nSource:\n"
)
_SUFFIX = '\nAnswer: "'
# Keep words together but retain boundaries within unsegmented scripts and
# around numbers/punctuation. Adjacent whitespace stays in the model input.
_UNIT_PATTERN = r"\p{Script=Latin}[\p{Script=Latin}\p{M}]*|\p{Nd}+|(?=\S)\X"
_UNIT_CACHE: list[Any] = []

_TYPED = {
    "number": re.compile(
        r"(?<!\d)[+-]?[$€£¥]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)"
    ),
    "date": re.compile(
        r"(?<!\d)(?:\d{4}-\d\d-\d\d|\d{4}年\d{1,2}月\d{1,2}日|"
        r"\d{1,2} [a-zA-Z]+ \d{4}|[a-zA-Z]+ \d{1,2},? \d{4})(?!\d)"
    ),
    "time": re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!\d)"),
}


def _unit_regex():
    if not _UNIT_CACHE:
        try:
            regex = importlib.import_module("regex")
        except ImportError as error:
            raise ImportError(
                "Clef pointer extraction requires the 'regex' package"
            ) from error
        _UNIT_CACHE.append(regex.compile(_UNIT_PATTERN))
    return _UNIT_CACHE[0]


def _require(condition: bool, message: str) -> None:
    """Malformed wire values are rejected as ValueError by the HTTP adapter."""
    if not condition:
        raise ValueError(message)


def _tokenize(tokenizer, text):
    out = tokenizer.tokenize_segment(text, allow_special=False)
    _require(isinstance(out, (list, tuple)) or isinstance(out, np.ndarray) and out.ndim == 1,
             "tokenizer must return a sequence of token ids")
    ids = []
    for value in out:
        _require(not isinstance(value, bool), "tokenizer returned a non-integer token id")
        try:
            token_id = operator.index(value)
        except TypeError:
            raise ValueError("tokenizer returned a non-integer token id") from None
        if token_id < 0:
            raise ValueError("tokenizer returned a negative token id")
        ids.append(int(token_id))
    return ids


def _validate_fields(fields):
    _require(isinstance(fields, dict), "fields must be a dict of named field specs")
    if not 1 <= len(fields) <= MAX_FIELDS:
        raise ValueError("expected 1 to 32 named fields")
    for name, spec in fields.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", name):
            raise ValueError("invalid field name")
        _require(isinstance(spec, dict), f"field {name!r} spec must be a dict")
        if set(spec) - {"type", "instructions", "null_threshold"}:
            raise ValueError(
                "supported field types: text, number, date, time; no conversions"
            )
        if spec.get("type") not in KINDS:
            raise ValueError(
                "supported field types: text, number, date, time; no conversions"
            )
        if "instructions" in spec and (
            not isinstance(spec["instructions"], str) or len(spec["instructions"]) > 4096
        ):
            raise ValueError(f"field {name!r} instructions must be a string of at most 4096 characters")
        if "null_threshold" in spec:
            threshold = spec["null_threshold"]
            if isinstance(threshold, bool) or not isinstance(
                threshold, (int, float, np.integer, np.floating)
            ):
                raise ValueError("expected null_threshold in [0,1]")
            value = float(threshold)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("expected null_threshold in [0,1]")
    return fields


def _validate_units(state, units):
    checked = []
    previous_stop = 0
    for unit in units:
        if not isinstance(unit, (tuple, list)) or len(unit) != 2:
            raise ValueError("source units must be (start, stop) pairs")
        start, stop = unit
        _require(all(isinstance(i, int) and not isinstance(i, bool) for i in (start, stop)),
                 "source unit bounds must be integers")
        start, stop = int(start), int(stop)
        if start < previous_stop or stop <= start or stop > len(state):
            raise ValueError("source units must be ordered spans within the state")
        previous_stop = stop
        checked.append((start, stop))
    return checked


def _encode(tokenizer, state, ordered_fields):
    """Build ``(ids, spans, units, rows)`` exactly as the Splash encoder."""
    _require(isinstance(state, str), "state must be source text")
    ids = _tokenize(tokenizer, _PREFIX)
    if len(ids) > MAX_CONTEXT_TOKENS:
        raise ValueError("Clef pointer input exceeds 16384 tokens")
    first = len(ids)
    units = []
    rows = []
    prev = 0
    for match in _unit_regex().finditer(state):
        rows.append(len(ids) - first)
        units.append(match.span())
        ids.extend(_tokenize(tokenizer, state[prev : match.end()]))
        prev = match.end()
        if len(ids) > MAX_CONTEXT_TOKENS:
            raise ValueError("Clef pointer input exceeds 16384 tokens")
    if not units:
        raise ValueError("nonblank source text required")
    source_tokens = len(ids) - first
    if source_tokens > 0 and (
        rows[0] < 0
        or any(b <= a for a, b in pairwise(rows))
        or rows[-1] >= source_tokens
    ):
        raise ValueError("tokenizer returned no tokens for a source unit")
    if source_tokens * len(ordered_fields) > MAX_SOURCE_TOKEN_FIELDS:
        raise ValueError("source tokens times fields exceeds 32768")
    spans = [[first, len(ids)]]
    for name, field in ordered_fields.items():
        prompt = field.get("instructions") or name
        ids.extend(_tokenize(tokenizer, "\nQuestion: " + prompt + _SUFFIX))
        begin = len(ids) - TAPS
        if begin < spans[0][1] or begin < 0:
            raise ValueError(
                "tokenizer produced fewer than four query tokens for a field"
            )
        spans.append([begin, len(ids)])
        if len(ids) > MAX_CONTEXT_TOKENS:
            raise ValueError("Clef pointer input exceeds 16384 tokens")
    return ids, spans, units, rows


def _validate_pointer_scores(scores, n_fields, source_tokens):
    _require(isinstance(scores, np.ndarray), "engine.clef_pointer_scores must return a NumPy array")
    if scores.dtype != np.float32:
        raise ValueError("engine.clef_pointer_scores must return float32 scores")
    expected = (FEATURE_ROWS, n_fields, TAPS, source_tokens)
    if tuple(scores.shape) != expected:
        raise ValueError(
            f"expected Clef pointer scores shape {expected}, got {tuple(scores.shape)}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite Clef pointer scores")
    return scores


def _unit_scores(scores, rows):
    """Reduce token affinities per source unit, as in the Splash readout."""
    unit_scores = np.maximum.reduceat(scores, rows, axis=-1)
    return np.ascontiguousarray(
        unit_scores.transpose(1, 3, 0, 2).reshape(scores.shape[1], len(rows), UNIT_FEATURES)
    )


def features(state, fields, scores, units):
    """Per-unit features from the ``(fields, units, 640)`` affinity matrix."""
    _require(isinstance(state, str), "state must be source text")
    _validate_fields(fields)
    units = _validate_units(state, units)
    if not units:
        raise ValueError("nonblank source text required")
    if not isinstance(scores, np.ndarray) or scores.ndim != 3:
        raise ValueError("Clef pointer scores must be a 3-D array")
    if tuple(scores.shape) != (len(fields), len(units), UNIT_FEATURES):
        raise ValueError(
            f"expected Clef pointer unit scores shape "
            f"{(len(fields), len(units), UNIT_FEATURES)}, got {tuple(scores.shape)}"
        )
    if scores.dtype.kind != "f":
        raise ValueError("Clef pointer scores must be floating point")
    scores = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite Clef pointer scores")
    # Each head has a different logit scale. Preserve both relative position
    # within the document and absolute strength across examples.
    centered = scores - scores.mean(1, keepdims=True)
    relative = centered / np.maximum(centered.std(1, keepdims=True), 0.5)
    local = []
    for i, (start, stop) in enumerate(units):
        s = state[start:stop]
        local.append(
            [
                s.isdecimal(),
                s.istitle(),
                s.isupper(),
                s.islower(),
                s.isalpha() and not s.isascii(),
                not s.isalnum(),
                s.isascii(),
                s in "$€£¥",
                s in ",，.。;；!！?？、",
                s in "-/:：",
                s in "\"'「」『』《》“”",
                start == 0 or state[start - 1].isspace(),
                stop == len(state) or state[stop].isspace(),
                i == 0,
                i == len(units) - 1,
                min(len(s), 12) / 12,
            ]
        )
    shape = np.broadcast_to(
        np.asarray(local, dtype=np.float32), (*scores.shape[:2], 16)
    )
    types = np.array(
        [[f["type"] == k for k in KINDS] for f in fields.values()], np.float32
    )
    kind = np.broadcast_to(types[:, None], (*scores.shape[:2], len(KINDS)))
    # The same literal can occur in different clauses. Let the convolutions
    # learn whether matching nearby question words distinguishes occurrences.
    words = [state[a:b].casefold() for a, b in units]
    breaks = (
        [0]
        + [i + 1 for i, word in enumerate(words) if word in ".!?;。！？；"]
        + [len(words)]
    )
    match = np.zeros((*scores.shape[:2], 2), np.float32)
    for i, (key, field) in enumerate(fields.items()):
        prompt = field.get("instructions") or key
        terms = {m.group().casefold() for m in _unit_regex().finditer(prompt)}
        match[i, :, 0] = [word.isalnum() and word in terms for word in words]
        for lo, hi in pairwise(breaks):
            match[i, lo:hi, 1] = min(float(match[i, lo:hi, 0].sum()), 3.0)
    return np.concatenate(
        [relative, np.clip(centered / 4, -4, 4), shape * 3, kind * 2, match * 6],
        axis=-1,
    )


def _inputs(state, fields, scores, units):
    x = features(state, fields, scores, units)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite Clef pointer features")
    # Separate document salience from evidence specific to this question.
    contrast = x[..., :640] - x[..., :640].mean(0, keepdims=True)
    return np.concatenate((x, contrast), -1)


def intervals(state, field, units):
    """All legal endpoint pairs for a literal, including repeated occurrences."""
    _require(isinstance(state, str), "state must be source text")
    if not isinstance(field, dict) or field.get("type") not in KINDS:
        raise ValueError(
            "supported field types: text, number, date, time; no conversions"
        )
    units = _validate_units(state, units)
    n = len(units)
    kind = field["type"]
    valid = np.arange(n)[:, None] + np.arange(WIDTH)[None, :] < n
    if kind == "text":
        return valid
    valid.fill(False)
    starts = {s: i for i, (s, _) in enumerate(units)}
    ends = {e: i for i, (_, e) in enumerate(units)}
    # Match from every start: a malformed word-date can overlap the year of
    # a valid ISO date. A currency prefix belongs to the literal, not its value.
    for start, i in starts.items():
        literal = _TYPED[kind].match(state, start)
        if literal is None:
            continue
        if kind == "number" and literal.group().startswith("$") and i:
            lo, hi = units[i - 1]
            if hi == start and re.fullmatch("[A-Z]{1,3}", state[lo:hi]):
                i -= 1
        j = ends.get(literal.end())
        if j is None or not 0 <= j - i < WIDTH:
            continue
        try:
            normalize(kind, literal.group())
        except (ValueError, OverflowError):
            continue
        valid[i, j - i] = True
    return valid


def normalize(kind, source):
    if kind == "text":
        return source
    if kind == "number":
        literal = re.sub(r"(?<![A-Za-z])[A-Z]{1,3}(?=\$)|[$€£¥,]", "", source)
        value = float(literal) if "." in literal else int(literal)
        if not math.isfinite(value):
            raise ValueError("nonfinite number")
        return value
    if kind == "time":
        return source.zfill(5 if source.count(":") == 1 else 8)
    for fmt in (
        "%Y-%m-%d",
        "%Y年%m月%d日",
        "%d %B %Y",
        "%B %d %Y",
        "%d %b %Y",
        "%b %d %Y",
    ):
        try:
            return date(*strptime(source.replace(",", ""), fmt)[:3]).isoformat()
        except ValueError:
            continue
    raise ValueError("invalid calendar date")


def joint(x, state, fields, units, weights):
    """Score start, end, interior, compatibility and abstention in one distribution."""
    if not isinstance(x, np.ndarray) or x.ndim != 3:
        raise ValueError("Clef pointer features must be a 3-D array")
    _validate_fields(fields)
    units = _validate_units(state, units)
    if x.shape[0] != len(fields) or x.shape[1] != len(units):
        raise ValueError("Clef pointer feature shape does not match fields/units")
    if x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("nonfinite Clef pointer features")

    def linear(v, name):
        return v @ weights[name + ".weight"].T + weights[name + ".bias"]

    h = np.maximum(0, linear(x, "encode"))
    for layer in ("local", "combine"):
        window = np.lib.stride_tricks.sliding_window_view(
            np.pad(h, ((0, 0), (2, 2), (0, 0))), 5, axis=1
        )
        h = np.maximum(0, linear(window.reshape(*x.shape[:2], -1), layer))
    z = linear(h, "pair")
    n = x.shape[1]
    ends = np.minimum(np.arange(n)[:, None] + np.arange(WIDTH)[None, :], n - 1)
    compat = np.einsum("bik,bijk->bij", z[:, :, 3:19], z[:, ends, 19:]) / 4
    prefix = np.pad(z[:, :, 2].cumsum(1), ((0, 0), (1, 0)))
    inside = (prefix[:, ends + 1] - prefix[:, :-1, None]) / (
        np.arange(WIDTH, dtype="f") + 1
    )
    types = [KINDS.index(f["type"]) for f in fields.values()]
    total = (
        z[:, :, 0, None]
        + z[:, ends, 1]
        + compat
        + inside
        + weights["length"][types, None, :]
    )
    valid = np.stack([intervals(state, f, units) for f in fields.values()])
    flat = np.where(valid, total, -np.inf).reshape(len(fields), -1)
    null = linear(h.max(1), "absent")
    return np.concatenate([flat, null], 1)


def answers(state, fields, units, logits, temperature):
    _require(isinstance(state, str), "state must be source text")
    _validate_fields(fields)
    units = _validate_units(state, units)
    if not isinstance(logits, np.ndarray) or logits.ndim != 2:
        raise ValueError("Clef pointer logits must be a 2-D array")
    if tuple(logits.shape) != (len(fields), len(units) * WIDTH + 1):
        raise ValueError(
            f"expected Clef pointer logits shape "
            f"{(len(fields), len(units) * WIDTH + 1)}, got {tuple(logits.shape)}"
        )
    if logits.dtype.kind != "f" or np.isnan(logits).any() or np.isposinf(logits).any():
        raise ValueError("nonfinite Clef pointer logits")
    if np.isneginf(logits).all(axis=1).any():
        raise ValueError("Clef pointer logits have no finite score")
    _require(not isinstance(temperature, bool) and isinstance(temperature, (int, float, np.integer, np.floating)),
             "invalid joint temperature")
    temperature = float(temperature)
    if not math.isfinite(temperature) or not 0 < temperature <= 10:
        raise ValueError("invalid joint temperature")
    results = {}
    for (name, f), scores in zip(fields.items(), logits):
        scaled = (scores - scores.max()) / temperature
        probs = np.exp(scaled)
        probs /= probs.sum()
        p_null = float(probs[-1])
        best = int(probs[:-1].argmax())
        has_span = math.isfinite(float(scores[best]))
        val, span = None, None
        if has_span:
            i, d = divmod(best, WIDTH)
            span = [units[i][0], units[i + d][1]]
            val = normalize(f["type"], state[slice(*span)])
        absent = not has_span or p_null >= f.get("null_threshold", 0.5)
        result = {
            "type": f["type"],
            "value": None if absent else val,
            "guess": val,
            "confidence": p_null if absent else float(probs[best]),
            "p_null": p_null,
        }
        if not absent:
            result["span" if f["type"] == "text" else "source_span"] = span
        results[name] = result
    return results


class ClefPointer:
    """Plain pointer-v2 joint head over ``engine.clef_pointer_scores``."""

    name = "pointer-v2"
    capabilities: ClassVar[dict[str, object]] = {"head": name, "types": list(KINDS), "max_fields": MAX_FIELDS,
                    "max_source_tokens_times_fields": MAX_SOURCE_TOKEN_FIELDS}

    _SHAPES: ClassVar[dict[str, tuple[int, ...]]] = {
        "length": (4, WIDTH),
        "encode.weight": (64, 1942),
        "encode.bias": (64,),
        "local.weight": (64, 320),
        "local.bias": (64,),
        "combine.weight": (48, 320),
        "combine.bias": (48,),
        "pair.weight": (35, 48),
        "pair.bias": (35,),
        "absent.weight": (1, 48),
        "absent.bias": (1,),
    }

    def __init__(self, path):
        _require(isinstance(path, (str, bytes, os.PathLike)), "Clef pointer head path must be a filesystem path")
        # Fail at load time, not on the first request, if the optional
        # 'regex' dependency for unit segmentation is unavailable.
        _unit_regex()
        try:
            with np.load(path, allow_pickle=False) as archive:
                keys = set(archive.files)
                if keys & {"layer", "center", "basis"}:
                    raise ValueError(
                        "hidden-projection Clef pointer heads are not supported"
                    )
                expected = set(self._SHAPES) | {"version", "temperature"}
                if keys != expected:
                    raise ValueError(
                        "invalid Clef pointer head keys: "
                        f"missing={sorted(expected - keys)} "
                        f"extra={sorted(keys - expected)}"
                    )
                version = archive["version"]
                if (
                    version.ndim != 0
                    or version.dtype.kind not in "iu"
                    or int(version) != 2
                ):
                    raise ValueError("unsupported Clef pointer head version")
                temperature = archive["temperature"]
                if temperature.ndim != 0 or temperature.dtype.kind not in "fiu":
                    raise ValueError("invalid joint temperature")
                self.temperature = float(temperature)
                if not math.isfinite(self.temperature) or not (
                    0 < self.temperature <= 10
                ):
                    raise ValueError("invalid joint temperature")
                self.params = {}
                for key, shape in self._SHAPES.items():
                    value = archive[key]
                    if (
                        value.dtype != np.float32
                        or tuple(value.shape) != shape
                        or not np.isfinite(value).all()
                    ):
                        raise ValueError("invalid joint pointer parameter: " + key)
                    self.params[key] = np.array(value, dtype=np.float32, copy=True)
        except FileNotFoundError:
            raise
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"invalid Clef pointer head: {error}") from error

    def extract(self, engine, tok, state, fields):
        _validate_fields(fields)
        _require(isinstance(state, str), "state must be source text")
        # The backbone is causal. Do not let a JSON serializer's object order
        # change what earlier question context any later field can see.
        ordered = dict(sorted(fields.items()))
        ids, spans, units, rows = _encode(tok, state, ordered)
        _require(callable(getattr(engine, "clef_pointer_scores", None)),
                 "engine must provide clef_pointer_scores(ids, spans)")
        scores = _validate_pointer_scores(
            engine.clef_pointer_scores(ids, spans), len(ordered), spans[0][1] - spans[0][0]
        )
        unit_scores = _unit_scores(scores, rows)
        logits = joint(
            _inputs(state, ordered, unit_scores, units),
            state,
            ordered,
            units,
            self.params,
        )
        out = answers(state, ordered, units, logits, self.temperature)
        return {name: out[name] for name in fields}, len(ids)
