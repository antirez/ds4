"""Grade a coding trial in a temporary copy of its stage snapshot."""

import argparse
from pathlib import Path
import tempfile
import subprocess as sp
import sys
import json
import shutil
import os
import ctypes
import random

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("stage", type=int, choices=range(1, 5))
parser.add_argument("task", choices=("ledger", "prefix"))
args = parser.parse_args()
if not __debug__:
    parser.error("this grader uses assertions and requires normal Python mode")
out = args.directory.resolve()
stage = args.stage
r = out / ("stage" + str(stage))
kind = args.task
store = tempfile.TemporaryDirectory()
tmp = Path(store.name)
repo = tmp / "repo"
shutil.copytree(r, repo)
checks = {}


def test(name, fn):
    try:
        fn()
        checks[name] = "pass"
    except Exception as e:
        checks[name] = str(e)[:250] or type(e).__name__


def run(argv, inp=None, tm=20):
    return sp.run(
        argv,
        cwd=repo,
        input=inp,
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        timeout=tm,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )


def ok(p):
    assert p.returncode == 0, (p.returncode, p.stderr[-180:])
    return p.stdout


def failed(p):
    assert p.returncode != 0 and not p.stdout, (p.returncode, p.stdout[-120:])


def eq(a, b):
    assert a == b, (str(a)[:100], str(b)[:100])


def py(code):
    ok(run([sys.executable, "-c", code]))


def cli(*args, inp=None):
    return run([sys.executable, "stockctl.py", *map(str, args)], inp)


def lines(path, events):
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events))


if kind == "ledger":
    test(
        "original API",
        lambda: py(
            "from stock import balances as b;assert b(iter([{'item':'p','delta':9},{'item':'p','delta':-9},{'item':'β','delta':0}]))=={'p':0,'β':0}"
        ),
    )
    test(
        "transfers/purity",
        lambda: py("""from stock import balances
import copy
e=[{'item':'a','delta':10},{'src':'a','dst':'b','qty':8},{'src':'b','dst':'a','qty':8}]
v=copy.deepcopy(e);assert balances(iter(e))=={'a':10,'b':0} and e==v"""),
    )
    for name, e in {
        "overdraft": {"item": "a", "delta": -1},
        "bool delta": {"item": "q", "delta": True},
        "float": {"item": "a", "delta": 0.5},
        "empty name": {"item": "", "delta": 3},
        "wrong type name": {"item": 9, "delta": 2},
        "self transfer": {"src": "a", "dst": "a", "qty": 1},
        "unknown field": {"item": "x", "delta": 2, "reason": "x"},
        "qty zero": {"src": "a", "dst": "b", "qty": 0},
        "bool qty": {"src": "a", "dst": "b", "qty": True},
        "transfer overdraft": {"src": "a", "dst": "b", "qty": 3},
    }.items():
        setup = [] if name == "overdraft" else [{"item": "a", "delta": 2}]
        test(
            name,
            lambda e=e, setup=setup: py(
                "from stock import balances\ntry: balances("
                + repr(setup + [e])
                + ")\nexcept ValueError: pass\nelse: raise AssertionError('accepted invalid input')"
            ),
        )

    def randomized():
        rng = random.Random(9382)
        ev = [{"item": k, "delta": 100} for k in "abcd"]
        expected = dict.fromkeys("abcd", 100)
        for _ in range(150):
            a, b = rng.sample(list("abcd"), 2)
            q = min(expected[a], rng.randint(1, 9))
            if q:
                ev.append({"src": a, "dst": b, "qty": q})
                expected[a] -= q
                expected[b] += q
        py(
            "from stock import balances;assert balances(iter("
            + repr(ev)
            + "))=="
            + repr(expected)
        )

    test("150 generated transfers", randomized)
    l = tmp / "inventory.jsonl"
    b = tmp / "batch.jsonl"
    old = {"item": "tea", "delta": 12}
    first = {"id": "β", "src": "tea", "dst": "coffee", "qty": 3}
    second = {"id": "e2", "item": "coffee", "delta": -3}
    conflict = dict(first, qty=2)

    def report(*args):
        return json.loads(ok(cli(*args)))

    if stage >= 2:

        def repeat():
            lines(l, [old])
            lines(b, [first, second, dict(reversed(list(first.items())))])
            eq(report("apply", l, b), {"tea": 9, "coffee": 0})
            eq(report("apply", l, b), {"tea": 9, "coffee": 0})
            eq(report(l), {"tea": 9, "coffee": 0})

        test("apply idempotent and legacy query", repeat)

        def wrong_last():
            lines(l, [old])
            start = l.read_bytes()
            lines(b, [first, dict(first, qty=7)])
            failed(cli("apply", l, b))
            eq(l.read_bytes(), start)

        test("conflict inside batch rolls back", wrong_last)

        def existing():
            lines(l, [old, first])
            start = l.read_bytes()
            lines(b, [second, conflict])
            failed(cli("apply", l, b))
            eq(l.read_bytes(), start)

        test("conflict with persisted ID rolls back", existing)

        def malformed():
            lines(l, [old])
            start = l.read_bytes()
            b.write_text(json.dumps(first) + "\n{{\n")
            failed(cli("apply", l, b))
            eq(l.read_bytes(), start)

        test("truncated JSON rolls back", malformed)

        def missing_id():
            lines(l, [old])
            lines(b, [old])
            start = l.read_bytes()
            failed(cli("apply", l, b))
            eq(l.read_bytes(), start)

        test("new batch requires ID", missing_id)

        def atomic():
            lines(l, [old])
            a = tmp / "old-link"
            os.link(l, a)
            start = a.read_bytes()
            lines(b, [first])
            eq(report("apply", l, b), {"tea": 9, "coffee": 3})
            eq(a.read_bytes(), start)

        test("atomic replacement", atomic)

        def absent():
            if l.exists():
                l.unlink()
            lines(b, [first])
            failed(cli("apply", l, b))
            assert not l.exists()

        test("failed creation leaves no ledger", absent)

        def missing():
            if l.exists():
                l.unlink()
            lines(b, [dict(old, id="z")])
            eq(report("apply", l, b), {"tea": 12})
            eq(report(l), {"tea": 12})

        test("initial creation", missing)

        def invalidprior():
            l.write_text(json.dumps(old) + "\nBROKEN\n")
            lines(b, [first])
            start = l.read_bytes()
            failed(cli("apply", l, b))
            eq(l.read_bytes(), start)

        test("validate preexisting ledger", invalidprior)
    if stage >= 3:
        for n, want in [
            (0, {}),
            (1, {"tea": 12}),
            (2, {"tea": 9, "coffee": 3}),
            (3, {"tea": 9, "coffee": 0}),
            (999, {"tea": 9, "coffee": 0}),
        ]:

            def hist(n=n, want=want):
                lines(l, [old, first, first, second])
                start = l.read_bytes()
                eq(report("at", l, n), want)
                eq(l.read_bytes(), start)

            test("history " + str(n), hist)
        for n in ("-1", "1.2", "abc"):
            test("bad cutoff " + n, lambda n=n: failed(cli("at", l, n)))

        def trailing():
            lines(l, [old, first, conflict])
            failed(cli("at", l, "0"))

        test("validate after cutoff", trailing)
    if stage >= 4:

        def audit():
            lines(l, [old, first, first, second])
            l.write_bytes(b"\n" + l.read_bytes() + b"\n")
            eq(
                report("audit", l),
                {"rows": 4, "events": 3, "balances": {"tea": 9, "coffee": 0}},
            )

        test("audit counts blank/duplicate", audit)

        def clash():
            lines(
                l,
                [
                    old,
                    first,
                    dict(old, delta=0, id="x"),
                    dict(item="coffee", delta=0, id="x"),
                ],
            )
            failed(cli("audit", l))

        test("audit catches net-neutral conflict", clash)
else:
    src = Path(os.environ.get("QWEN_QA_SOURCE", Path(__file__).resolve().parents[2]))
    lib = tmp / "parser.so"

    def original():
        ok(
            run(
                [
                    "cc",
                    "-I.",
                    "ds4_prompt_prefix.c",
                    str(src / "tests/test_prompt_prefix.c"),
                    "-o",
                    str(tmp / "original"),
                ]
            )
        )
        ok(run([str(tmp / "original")]))

    test("unmodified upstream C suite", original)
    ok(
        run(
            [
                "cc",
                "-shared",
                "-fPIC",
                "-O1",
                "-I.",
                "ds4_prompt_prefix.c",
                "-o",
                str(lib),
            ]
        )
    )

    class Turn(ctypes.Structure):
        _fields_ = [("role", ctypes.c_int), ("content", ctypes.c_char_p)]

    class Result(ctypes.Structure):
        _fields_ = [("turns", ctypes.POINTER(Turn)), ("count", ctypes.c_size_t)]

    c = ctypes.CDLL(str(lib))
    c.ds4_prompt_prefix_parse.argtypes = [
        ctypes.POINTER(Result),
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]

    def parse(input, want=None, error=None):
        result = Result()
        buf = ctypes.create_string_buffer(256)
        rc = c.ds4_prompt_prefix_parse(
            ctypes.byref(result), input, len(input), buf, 256
        )
        try:
            if error:
                assert rc != 0 and error in buf.value and not result.count, (
                    buf.value,
                    rc,
                )
            else:
                assert rc == 0, buf.value
                eq([result.turns[i].content for i in range(result.count)], want)
        finally:
            c.ds4_prompt_prefix_free(ctypes.byref(result))

    for k in [1, 2, 3, 7]:
        for role in [b"USER:", b"ASSISTANT:"]:
            row = b"\\" * k + role + b" y"
            test(
                role.decode() + str(k),
                lambda row=row: parse(
                    b"USER: a\n" + row + b"\nASSISTANT: z\n", [b"a\n" + row[1:], b"z"]
                ),
            )
    test(
        "literal first line",
        lambda: parse(
            b"USER: \\USER: y\nASSISTANT: \\ASSISTANT: z\n",
            [b"\\USER: y", b"\\ASSISTANT: z"],
        ),
    )
    test(
        "CRLF and BOM",
        lambda: parse(
            b"\xef\xbb\xbfUSER: a\r\n\\USER: foo\r\nASSISTANT: z\r\n",
            [b"a\r\nUSER: foo", b"z"],
        ),
    )
    test(
        "untouched other slashes",
        lambda: parse(
            b"USER: a\n \\USER: x\n\\Users: x\n\\USERx\nASSISTANT: z",
            [b"a\n \\USER: x\n\\Users: x\n\\USERx", b"z"],
        ),
    )
    test(
        "preserve physical error line",
        lambda: parse(b"USER: a\n\\USER: foo\nUSER: x\nASSISTANT: z", error=b"line 3"),
    )

    def many():
        lines = [
            b"\\" * (1 + i % 9) + b"ASSISTANT: " + str(i).encode() for i in range(200)
        ]
        parse(
            b"USER: a\n" + b"\n".join(lines) + b"\nASSISTANT: z",
            [b"a\n" + b"\n".join(x[1:] for x in lines), b"z"],
        )

    test("200 escaped lines", many)
    if stage >= 2:
        test("make prefixctl", lambda: ok(run(["make", "prefixctl"])))
        f = tmp / "input.txt"
        data = b'USER: a\x01\t"z"\n\\USER: literal\nASSISTANT: caf\xc3\xa9\\ok\nUSER: latest\nASSISTANT: final\n'
        f.write_bytes(data)
        expected = [
            {"role": "user", "content": 'a\x01\t"z"\nUSER: literal'},
            {"role": "assistant", "content": "café\\ok"},
            {"role": "user", "content": "latest"},
            {"role": "assistant", "content": "final"},
        ]

        def jsonout(args, want, inp=None):
            b = ok(run(["./prefixctl", *map(str, args)], inp))
            eq([json.loads(l) for l in b.splitlines()], want)

        test(
            "file JSON control characters and UTF-8",
            lambda: jsonout(["json", f], expected),
        )
        bad = tmp / "bad"
        bad.write_bytes(data + b"USER: unfinished")

        def invalid(args, inp=None):
            p = run(["./prefixctl", *map(str, args)], inp)
            failed(p)
            assert p.stderr

        test("invalid last turn emits nothing", lambda: invalid(["json", bad]))
        test("invalid command", lambda: invalid(["wrong", f]))
        if stage >= 3:
            test("pipe all", lambda: jsonout(["json", "-"], expected, data))
            for who in ("user", "assistant"):
                test(
                    "filter " + who,
                    lambda who=who: jsonout(
                        ["json", "--role", who, "-"],
                        [x for x in expected if x["role"] == who],
                        data,
                    ),
                )
            test("empty pipe", lambda: invalid(["json", "-"], b""))
            test(
                "invalid filtered part",
                lambda: invalid(["json", "--role", "assistant", bad]),
            )
        if stage >= 4:
            for i, n, want in [
                (0, 1, expected[:2]),
                (1, 1, expected[2:]),
                (3, 10, []),
                (0, 0, []),
                (1, 2**64 - 1, expected[2:]),
            ]:
                test(
                    "pair slice " + str((i, n)),
                    lambda i=i, n=n, want=want: jsonout(
                        ["slice", i, n, "-"], want, data
                    ),
                )
            for arg in ("-1", "+1", "1x", "", str(2**64)):
                test(
                    "invalid decimal " + repr(arg),
                    lambda arg=arg: invalid(["slice", arg, 1, f]),
                )
            test(
                "empty window still validates",
                lambda: invalid(["slice", "0", "0", bad]),
            )
print(json.dumps(checks, indent=2))
sys.exit(any(result != "pass" for result in checks.values()))
