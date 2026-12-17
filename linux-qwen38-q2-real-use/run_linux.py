#!/usr/bin/env python3
"""Matched Linux/Borealis Qwen3.8-Flash-Next-Q2 real-use benchmark matching X10 macOS suite."""
import ast
import csv
import datetime
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import threading
import time
from statistics import mean, median

REPO = Path("/home/dante/Projects/ds4")
X10 = Path("/run/media/dante/X10/ds4-profiles/2026-11-26-qwen38-q2-real-use")
OUT = REPO / "linux-qwen38-q2-real-use"
MODEL = REPO / "gguf/Qwen3.8-Flash-Next-Q2.gguf"
ICD = "/home/dante/Projects/aurora/mesa/build/src/asahi/vulkan/asahi_devenv_icd.aarch64.json"
AGX_STATS = Path("/sys/devices/platform/soc/406400000.gpu/agx_stats")
NVME_STAT = Path("/sys/block/nvme0n1/stat")
GB = 1024**3

CASES = {r["name"]: r for r in json.loads((X10 / "workloads.json").read_text())}
ORDER = ["first_request", "chat", "coding", "technical_brief", "document", "follow_up", "tool_call", "sampled_writing"]
MODES = ["resident", "resident-mtp", "ssd", "ssd-mtp"]


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def progress(msg):
    line = f"{utc()} {msg}"
    print(line, flush=True)
    with (OUT / "progress.log").open("a") as f:
        print(line, file=f)


def disk():
    parts = NVME_STAT.read_text().split()
    return dict(internal_read_B=int(parts[2]) * 512, internal_write_B=int(parts[6]) * 512)


def read_agx():
    if not AGX_STATS.exists():
        return {}
    out = {}
    for line in AGX_STATS.read_text().splitlines():
        k, v = line.split()
        out[k] = int(v)
    return out


def proc_stats(pid):
    res = {}
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                res[k.strip()] = int(v.strip())
    except OSError:
        pass
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:")):
                k, v = line.split(":", 1)
                res[k.strip() + "_kB"] = int(v.strip().split()[0])
    except OSError:
        pass
    return res


def observe(pid, out, phase, stop):
    prev_agx = read_agx()
    prev_t = time.monotonic()
    with (out / "telemetry.jsonl").open("w", buffering=1) as f:
        while not stop.is_set():
            stop.wait(1.0)
            now = time.monotonic()
            agx = read_agx()
            dt = max(now - prev_t, 1e-6)
            row = dict(utc=utc(), mono=now, phase=phase[0])
            row.update(proc_stats(pid))
            row.update(disk())
            if agx:
                row["agx_pstate"] = agx.get("pstate")
                row["agx_power_mw"] = agx.get("power_mw")
                row["agx_util_max"] = max(agx.get(f"util{i}", 0) for i in (1, 2, 3, 4))
                row["agx_temp_raw"] = agx.get("temperature_raw")
                if prev_agx and "busy_ns" in agx and "busy_ns" in prev_agx:
                    row["agx_busy_ratio"] = min(1.0, max(0.0, (agx["busy_ns"] - prev_agx["busy_ns"]) / (dt * 1e9)))
            prev_agx = agx
            prev_t = now
            print(json.dumps(row), file=f)


def request(port, body):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    packed = json.dumps(body).encode()
    events = []
    try:
        start = time.monotonic()
        con.request("POST", "/v1/chat/completions", packed, {"Content-Type": "application/json"})
        res = con.getresponse()
        if res.status != 200:
            raise RuntimeError((res.status, res.read()[:400]))
        for line in res:
            now = time.monotonic() - start
            if line.startswith(b"data:"):
                data = line[5:].strip()
                if data == b"[DONE]":
                    wall = now
                    break
                events.append([now, json.loads(data)])
        else:
            raise RuntimeError("stream ended before DONE")
    finally:
        con.close()
    usage = next(x["usage"] for _, x in events if x.get("usage"))
    payloads, texts, calls = [], [], []
    finish = None
    for t, e in events:
        for choice in e.get("choices", []):
            d = choice.get("delta", {})
            if d.get("content") or d.get("tool_calls") or d.get("reasoning_content"):
                payloads.append(t)
            if d.get("content"):
                texts.append(d["content"])
            if d.get("tool_calls"):
                calls.extend(d["tool_calls"])
            finish = choice.get("finish_reason") or finish
    if not payloads or finish in (None, "error"):
        raise RuntimeError(("bad response", finish, events[-3:]))
    return dict(
        start_mono=start,
        end_mono=start + wall,
        e2e_s=wall,
        ttft_s=payloads[0],
        visible_events=len(payloads),
        payload_gaps_s=[b - a for a, b in zip(payloads, payloads[1:])],
        finish=finish,
        usage=usage,
        output="".join(texts),
        tool_deltas=calls,
        events=events,
    )


def quant(v, q):
    if not v:
        return None
    v = sorted(v)
    p = (len(v) - 1) * q
    i = int(p)
    return v[i] + (p - i) * (v[min(i + 1, len(v) - 1)] - v[i])


def canonical_tools(deltas):
    calls = {}
    for d in deltas:
        c = calls.setdefault(d["index"], dict(name="", arguments=""))
        for k in c:
            c[k] += d.get("function", {}).get(k, "")
    for c in calls.values():
        try:
            c["arguments"] = json.loads(c["arguments"])
        except ValueError:
            pass
    return list(calls.values())


def quality(name, output, tools):
    if name == "document":
        try:
            return json.loads(re.search(r"\{[^{}]+\}", output)[0]) == dict(lead="Ash", reference="QL-332", crates=27)
        except Exception:
            return False
    if name == "follow_up":
        return all(w in output.lower() for w in ("service counter", "replaced", "handheld cradle"))
    if name == "tool_call":
        return tools == [dict(name="lookup_train", arguments=dict(origin="Madrid", destination="Valencia", date="2026-12-04"))]
    if name == "coding":
        try:
            src = output.strip()
            if src.startswith("```"):
                src = src.split("\n", 1)[1].rsplit("```", 1)[0]
            tree = ast.parse(src)
            return any(isinstance(n, ast.FunctionDef) and n.name == "merge_intervals" for n in tree.body) and sum(
                isinstance(n, ast.Assert) for n in ast.walk(tree)
            ) >= 3
        except SyntaxError:
            return False
    return None


def make_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS4_")}
    env["VK_DRIVER_FILES"] = ICD
    env["HK_SYSMEM"] = "53687091200"
    return env


def run_mode(mode):
    out = OUT / mode
    if (out / "complete").exists():
        progress(f"skipping already complete {mode}")
        return
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    argv = [
        str(REPO / "ds4-server"),
        "-m", str(MODEL),
        "--backend", "vulkan",
        "--ctx", "8192",
        "--prefill-chunk", "1024",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if mode.startswith("ssd"):
        argv += ["--ssd-streaming"]
    if mode.endswith("mtp"):
        argv += ["--mtp", "--mtp-timing"]

    meta = dict(mode=mode, argv=argv, utc_start=utc(), icd=ICD)
    dump(out / "run.json", meta)
    logpath = out / "server.log"
    phase = ["startup"]
    stop = threading.Event()
    progress(f"starting {mode}")
    with logpath.open("w") as log:
        sys_before = disk()
        start = time.monotonic()
        srv = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=make_env())
        mon = threading.Thread(target=observe, args=(srv.pid, out, phase, stop), daemon=True)
        mon.start()
        try:
            while True:
                if srv.poll() is not None:
                    raise RuntimeError(("startup exit", srv.returncode, logpath.read_text()[-1200:]))
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                    c.request("GET", "/v1/models")
                    r = c.getresponse()
                    if r.status == 200 and r.read():
                        break
                except OSError:
                    pass
                finally:
                    c.close()
                if time.monotonic() - start > 300:
                    raise TimeoutError("startup")
                time.sleep(0.05)
            meta["ready_s"] = time.monotonic() - start
            meta["startup_internal_read_B"] = disk()["internal_read_B"] - sys_before["internal_read_B"]
            progress(f"{mode} ready in {meta['ready_s']:.2f}s (disk {meta['startup_internal_read_B']/GB:.2f} GiB)")
            history = []
            for name in ORDER:
                fixture = CASES[name].copy()
                fixture.pop("name")
                body = dict(
                    model="qwen3.8-flash-next-chat",
                    temperature=0,
                    seed=4931,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                body.update(fixture)
                if name == "follow_up":
                    body["messages"] = history + body["messages"]
                phase[0] = name
                begin = logpath.stat().st_size
                before = {**disk(), **proc_stats(srv.pid)}
                result = request(port, body)
                after = {**disk(), **proc_stats(srv.pid)}
                result.update(name=name, mode=mode, request=body, log_offset=begin, before=before, after=after)
                dump(out / (name + ".json"), result)
                if name == "document":
                    history = body["messages"] + [dict(role="assistant", content=result["output"])]
                u = result["usage"]
                progress(
                    f"{mode} {name}: {u['prompt_tokens']} in ({u['prompt_tokens_details']['cached_tokens']} cached), "
                    f"{u['completion_tokens']} out, TTFT {result['ttft_s']:.2f}s, wall {result['e2e_s']:.2f}s"
                )
            phase[0] = "shutdown"
            (out / "complete").write_text("complete\n")
        except Exception as e:
            meta["error"] = repr(e)
            progress(f"{mode} FAILED: {e!r}")
        finally:
            if srv.poll() is None:
                srv.send_signal(signal.SIGINT)
                try:
                    srv.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    srv.kill()
                    srv.wait()
                    meta["forced_shutdown"] = True
            stop.set()
            mon.join(timeout=5)
            meta.update(exit_code=srv.returncode, utc_end=utc())
            dump(out / "run.json", meta)


def run_cli_detail():
    out = OUT / "cli-detail"
    out.mkdir(parents=True, exist_ok=True)
    prompt_file = X10 / "metal-detail/prompt.txt"
    for tag, extra_env in [("clean", {}), ("profile", {"DS4_VULKAN_PROFILE": "1"})]:
        if (out / f"{tag}.done").exists():
            continue
        env = make_env()
        env.update(extra_env)
        argv = [
            str(REPO / "ds4"),
            "-m", str(MODEL),
            "--backend", "vulkan",
            "--ctx", "8192",
            "--prefill-chunk", "1024",
            "--nothink",
            "--temp", "0",
            "--seed", "4931",
            "-n", "24",
            "--prompt-file", str(prompt_file),
        ]
        progress(f"starting cli-detail {tag}")
        t0 = time.monotonic()
        p = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=300)
        dt = time.monotonic() - t0
        (out / f"{tag}.stdout.txt").write_text(p.stdout)
        (out / f"{tag}.stderr.txt").write_text(p.stderr)
        dump(out / f"{tag}.meta.json", dict(argv=argv, exit_code=p.returncode, wall_s=dt, extra_env=extra_env))
        (out / f"{tag}.done").write_text("done\n")
        progress(f"finished cli-detail {tag}: rc={p.returncode}, wall={dt:.2f}s")


def summarize():
    measured, launches = [], []
    for mode in MODES:
        d = OUT / mode
        if not (d / "complete").exists():
            continue
        meta = json.loads((d / "run.json").read_text())
        log = (d / "server.log").read_bytes()
        txt = log.decode(errors="replace")
        tele = [json.loads(l) for l in (d / "telemetry.jsonl").read_text().splitlines() if l.strip()]
        reqs = sorted((json.loads((d / (n + ".json")).read_text()) for n in ORDER), key=lambda r: r["log_offset"])
        for i, r in enumerate(reqs):
            name = r["name"]
            u = r["usage"]
            seg = log[r["log_offset"] : reqs[i + 1]["log_offset"] if i + 1 < len(reqs) else None].decode(errors="replace")
            prep = re.findall(r"prompt done ([\d.]+)s", seg)
            dec = re.findall(r"gen=(\d+) [^\n]*?decoding chunk=[\d.]+ t/s avg=([\d.]+) t/s ([\d.]+)s", seg)
            cache = u["prompt_tokens_details"]["cached_tokens"]
            tools = canonical_tools(r["tool_deltas"])
            obj = json.dumps([r["output"], tools], sort_keys=True, ensure_ascii=False).encode()
            td, tb = r["after"], r["before"]
            gaps = r["payload_gaps_s"]
            server_prefill_s = float(prep[-1]) if prep else None
            server_decode_s = float(dec[-1][2]) if dec else None
            decode_tps = float(dec[-1][1]) if dec else None
            measured.append(
                dict(
                    mode=mode,
                    case=name,
                    prompt_tokens=u["prompt_tokens"],
                    cached_tokens=cache,
                    new_prompt_tokens=u["prompt_tokens"] - cache,
                    output_tokens=u["completion_tokens"],
                    finish=r["finish"],
                    ttft_s=r["ttft_s"],
                    e2e_s=r["e2e_s"],
                    server_prefill_s=server_prefill_s,
                    prefill_tps=(u["prompt_tokens"] - cache) / server_prefill_s if server_prefill_s else None,
                    server_decode_s=server_decode_s,
                    decode_tps=decode_tps,
                    gap_p95_ms=(quant(gaps, 0.95) or 0) * 1000,
                    internal_read_GiB=(td["internal_read_B"] - tb["internal_read_B"]) / GB,
                    output_sha256=hashlib.sha256(obj).hexdigest(),
                    target_check=quality(name, r["output"], tools),
                )
            )
        cases = [r for r in measured if r["mode"] == mode and r["case"] != "first_request"]
        first = next(r for r in measured if r["mode"] == mode and r["case"] == "first_request")
        acc = re.findall(r"(\d+) verify cycles, (\d+) first drafts accepted", txt)
        planned = re.findall(r"= ([\d.]+) GiB planned", txt)
        active_tele = [x for x in tele if x.get("phase") not in ("startup", "shutdown")]
        launches.append(
            dict(
                mode=mode,
                ready_s=meta.get("ready_s"),
                first_ttft_s=first["ttft_s"],
                suite_s=sum(v["e2e_s"] for v in cases),
                pooled_decode_tps=sum(v["output_tokens"] for v in cases) / sum(v["server_decode_s"] for v in cases if v["server_decode_s"]),
                suite_internal_read_GiB=sum(v["internal_read_GiB"] for v in cases),
                startup_internal_read_GiB=meta.get("startup_internal_read_B", 0) / GB,
                planned_GiB=float(planned[-1]) if planned else None,
                peak_rss_GiB=max((x.get("VmRSS_kB", 0) for x in tele), default=0) / (1024**2),
                mean_gpu_W=mean([x["agx_power_mw"] / 1000.0 for x in active_tele if "agx_power_mw" in x]) if active_tele else None,
                mean_gpu_busy=mean([x["agx_busy_ratio"] for x in active_tele if "agx_busy_ratio" in x]) if active_tele else None,
                verify_cycles=sum(int(c) for c, a in acc) if acc else None,
                accepted_first=sum(int(a) for c, a in acc) if acc else None,
            )
        )
    if measured:
        with (OUT / "requests.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(measured[0]))
            w.writeheader()
            w.writerows(measured)
    if launches:
        with (OUT / "launches.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(launches[0]))
            w.writeheader()
            w.writerows(launches)
    for l in launches:
        print("LAUNCH:", json.dumps(l))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for m in MODES:
        run_mode(m)
    summarize()
    run_cli_detail()
    progress("ALL DONE")
