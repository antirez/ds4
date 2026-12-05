"""Exercise duplicate IDs and invalid trailing events on a saved ledger snapshot."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile


def main():
    directory = Path(sys.argv[1]).resolve()
    opening = {"item": "tea", "delta": 3}
    transfer = {"id": "x", "src": "tea", "dst": "coffee", "qty": 3}
    change = {**transfer, "qty": 2}
    cases = (
        ("conflict", [{"item": "tea", "delta": 12}, transfer, change], None),
        ("overdraft", [opening, {"item": "tea", "delta": -4}], None),
        (
            "valid replay",
            [opening, transfer, transfer],
            [{}, {"tea": 3}, {"tea": 0, "coffee": 3}],
        ),
    )
    result = {}
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "ledger.jsonl"
        for name, rows, expected in cases:
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            for cutoff in (0, 1, 999):
                r = subprocess.run(
                    [sys.executable, "-B", "stockctl.py", "at", str(path), str(cutoff)],
                    cwd=directory,
                    capture_output=True,
                    timeout=10,
                )
                if expected is None:
                    passed = r.returncode != 0 and not r.stdout
                else:
                    try:
                        passed = (
                            r.returncode == 0
                            and json.loads(r.stdout) == expected[min(cutoff, 2)]
                        )
                    except ValueError:
                        passed = False
                result[f"{name}, cutoff {cutoff}"] = passed
    print(json.dumps(result, indent=2))
    sys.exit(not all(result.values()))


if __name__ == "__main__":
    main()
