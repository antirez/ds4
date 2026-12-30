"""Loopback Chat Completions test. Run python3 tests/test_agent_api.py after make ds4-agent."""
import base64
import contextlib
import json
import fcntl
import pty
import select
import struct
import termios
import time
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

binary = Path(__file__).resolve().parents[1] / 'ds4-agent'
key = "fake-api-key-never-log-this"
# Small red PNG
image = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")


def call(i, args, name=None):
    item = {'index': i, 'function': {'arguments': args}}
    if name:
        item.update(id=f'call-{i}', type='function')
        item['function']['name'] = name
    return item


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['content-length'])))
        self.server.requests.append((self.path, self.headers['Authorization'], req))
        case = req['model']
        self.send_response(401 if case == 'error' else 200)
        self.end_headers()

        def event(obj):
            line = 'data: ' + json.dumps(obj, ensure_ascii=False) + '\r\n\r\n'
            raw = line.encode()
            for offset in range(0, len(raw), 7):
                self.wfile.write(raw[offset:offset+7])

        def send(finish=None, **delta):
            event({'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})

        if case == 'error':
            self.wfile.write(b'{"error":{"message":"Denied"}}')
            return
        if case == 'plain':
            self.wfile.write(b'{"choices":[{"message":{"content":"plain OK"},"finish_reason":"stop"}]}')
            return
        self.wfile.write(b': ping\r\n\r\n')
        used = 100
        if case == 'compact':
            if 'tools' not in req:
                # The provider counts private thinking against max_tokens too.
                send(reasoning="private summary reasoning")
                if req['max_tokens'] >= 5195:
                    send(content="Keep this handoff.")
                    send("stop")
                else:
                    send("length")
            elif len(self.server.requests) == 1:
                used = 115096
                send(tool_calls=[call(0, '{"command":"echo once >> marker"}', 'bash')])
                send("tool_calls")
            else:
                send(content="Continued.")
                send("stop")
        elif case == 'chat' and req['messages'][-1]['content'] == 'Run the check.':
            # Leave a marker that catches accidental re-execution during replay.
            command = 'echo once >> marker; echo SAPPHIRE482'
            send(tool_calls=[call(0, json.dumps({'command': command}), 'bash')])
            send('tool_calls')
        elif case == 'chat':
            send(content="Plan: remember FALCON153" if 'tools' in req else "summary MARK838")
            send("stop")
        elif case in ('tools', 'usage_finish') and len(req['messages']) > 2:
            send(content="Finished ✓")
            send("stop")
        else:
            send(reasoning="hidden reasoning", reasoning_details=[
                {"type": "reasoning.encrypted", "data": "opaque1", "index": 0}])
            send(reasoning_details=[{"type": "reasoning.encrypted", "data": "opaque2", "index": 1}])
            send(content="I will try.")
            send(tool_calls=[call(0, '{"path":"out",', 'write'),
                             call(1, '{"comm', 'bash')])
            second = json.dumps({'command': 'printf "%s" "$DS4_API_KEY$OPENROUTER_API_KEY$OPENAI_API_KEY"; grep "some input" "$DS4_CHAT_LOG"; cat out'})[6:]
            send(tool_calls=[call(1, second if case != 'malformed' else 'and": '),
                             call(0, '"content":"caffè\\n"}')])
            send(tool_calls=[call(2, '{"path":"one.png"}', 'view_image')])
            send(tool_calls=[call(3, '{"path":"broken.png"}', 'view_image')])
            if case == 'disconnect':
                return
            send("length" if case == 'length' else "tool_calls")
        choices = []
        if case in ('usage_finish', 'conflict', 'late_text', 'late_call'):
            # Mistral on OpenRouter repeats the finish reason with the usage.
            reason = 'tool_calls' if len(req['messages']) == 2 else 'stop'
            delta = {'content': '', 'role': 'assistant'}
            if case == 'conflict':
                reason = 'length'
            if case == 'late_text':
                delta['content'] = 'more'
            if case == 'late_call':
                delta['tool_calls'] = [call(0, '{}')]
            choices.append({'index': 0, 'delta': delta, 'finish_reason': reason})
        event({'choices': choices, 'usage': {'prompt_tokens': used, 'completion_tokens': 5}})
        if case != 'missing_done':
            self.wfile.write(b'data: [DONE]\n\n')


@contextlib.contextmanager
def server():
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as httpd:
        httpd.requests = []
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{httpd.server_port}/v1', httpd.requests
        finally:
            httpd.shutdown()
            thread.join()


def test_cases():
    with server() as (url, requests):
        for model in ['tools', 'usage_finish', 'compact', 'conflict', 'late_text', 'late_call',
                      'length', 'disconnect', 'missing_done', 'malformed', 'error', 'plain']:
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                (home / 'one.png').write_bytes(image)
                (home / 'broken.png').write_bytes(image[:44])  # intact header, truncated data
                requests.clear()
                env = dict(os.environ, HOME=tmp, DS4_API_KEY=key,
                           OPENROUTER_API_KEY=key, OPENAI_API_KEY=key, NO_PROXY='*')
                cmd = [binary, '--api', url, '-m', model, '--non-interactive',
                       '--trace', 'trace', '-p', 'some input', '--seed', '4294967299',
                       '--min-p', '0.05', '-n', '2048']
                if model == 'compact':
                    cmd += ['--ctx', '131072', '--think']
                result = subprocess.run(cmd, env=env, capture_output=True, timeout=15, cwd=tmp)
                output = (result.stdout + result.stderr).decode()
                assert requests, output
                path, auth, req = requests[0]
                assert path == '/v1/chat/completions' and auth == 'Bearer ' + key
                assert req['messages'][-1] == {'role': 'user', 'content': 'some input'}
                assert req['seed'] == 4294967299 and req['max_tokens'] == 2048
                assert req['stream'] and abs(req['min_p'] - 0.05) < 1e-6
                assert {'edit', 'write', 'bash', 'view_image'} <= {t['function']['name'] for t in req['tools']}
                assert key not in output and key not in (home / 'trace').read_text()
                if model in ('tools', 'usage_finish'):
                    assert result.returncode == 0 and len(requests) == 2, output
                    assert 'Finished ✓' in output and 'hidden reasoning' in output
                    assert (home / 'out').read_text() == "caffè\n"
                    messages = requests[1][2]['messages']
                    assert [m['role'] for m in messages] == ['system','user','assistant','tool','tool','tool','tool','user']
                    assert [m['tool_call_id'] for m in messages[3:7]] == [f'call-{i}' for i in range(4)]
                    assert 'invalid or unsupported PNG' in messages[6]['content']
                    assert 'some input' in messages[4]['content'] and 'caffè' in messages[4]['content']
                    assert [d['data'] for d in messages[2]['reasoning_details']] == ['opaque1', 'opaque2']
                    assert key not in str(messages) and 'hidden reasoning' not in str(messages)
                    data = messages[-1]['content'][1]['image_url']['url']
                    assert base64.b64decode(data.split(',')[1]) == image
                elif model == 'compact':
                    assert result.returncode == 0 and len(requests) == 3, output
                    assert requests[1][2]['max_tokens'] == 8192
                    assert requests[2][2]['max_tokens'] == 2048
                    assert 'Keep this handoff.' in str(requests[2][2]['messages'])
                    assert 'private summary reasoning' not in output + str(requests[2][2])
                    assert (home / 'marker').read_text() == 'once\n'
                elif model == 'plain':
                    assert result.returncode == 0 and 'plain OK' in output, output
                else:
                    assert result.returncode != 0 and not (home / 'out').exists(), output
                    if model == 'error':
                        assert '401' in output and 'Denied' in output, output
                print(model, 'OK')


def interactive(model_path=None):
    """Test the actual editor. Set DS4_AGENT_LOCAL_MODEL to also cross the KV boundary."""
    with server() as (url, requests), tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, HOME=tmp, TERM='xterm-256color', NO_PROXY='*', DS4_API_KEY=key)
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 32, 160, 0, 0))
        proc = subprocess.Popen([binary, '--api', url, '-m', 'chat', '--trace', tmp+'/trace',
                                 '--nothink', '--temp', '0', '-c', '8192', '-n', '1024'],
                                env=env, stdin=slave, stdout=slave, stderr=slave, cwd=tmp)
        os.close(slave)
        buf = b''

        def expect(text, timeout=8):
            nonlocal buf
            deadline = time.monotonic() + timeout
            while text.encode() not in buf:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([master], [], [], left)[0]:
                    raise AssertionError((text, buf[-1000:]))
                try:
                    data = os.read(master, 16384)
                except OSError:
                    data = b''
                if not data:
                    raise AssertionError((text, proc.poll(), buf[-1000:]))
                buf += data
            buf = buf.split(text.encode(), 1)[1]

        def enter(text):
            os.write(master, (text + '\r').encode())

        try:
            expect('ds4-agent [API]>')
            enter('Please propose a short plan.')
            expect('FALCON153')
            expect('ready')
            enter('/local nonexistent-file.gguf')
            expect('Still using the API.')
            expect('ready')
            def local_prompt(question):
                trace = Path(tmp) / 'trace'
                before = trace.read_text().count('generation finished')
                enter(question)
                # The TUI saves/restores its cursor between tokens. Wait for
                # generation to finish, then check the full text in the next POST.
                deadline = time.monotonic() + 120
                while trace.read_text().count('generation finished') == before:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise AssertionError(buf[-600:])
                    if select.select([master], [], [], 0.1)[0]:
                        os.read(master, 16384)
                time.sleep(0.2)
                enter('/connect')
                expect('The next request includes this conversation.')
                expect('ready')

            if model_path:
                enter('/local ' + model_path)
                expect('Conversation retained.', 120)
                expect('ds4-agent>')
                expect('| idle')
                local_prompt('Reply with just the code word in the plan.')
                enter('Check the code word.')
                expect('FALCON153')
                expect('ready')
                m = requests[-1][2]['messages']
                assert [v['role'] for v in m] == ['system','user','assistant','user','assistant','user'], m
                assert 'FALCON153' in m[-2]['content'] and 'FALCON153' in m[2]['content']
                assert 'code word in the plan' in m[3]['content']
                enter('Run the check.')
                expect('FALCON153')
                expect('ready')
                enter('/local')
                expect('Conversation retained.')
                expect('| idle')
                local_prompt('Repeat just the SAPPHIRE code from the bash output.')
                enter('Review.')
                expect('FALCON153')
                expect('ready')
                m = requests[-1][2]['messages']
                assert [v['role'] for v in m[-7:]] == ['user','assistant','tool','assistant','user','assistant','user'], m
                assert 'SAPPHIRE482' in m[-5]['content']
                assert 'SAPPHIRE482' in m[-2]['content'], m[-2]
                assert (Path(tmp) / 'marker').read_text() == 'once\n'
            port = url.split(':')[-1].split('/')[0]
            enter('/connect 127.0.0.1 ' + port + ' inline-secret chat')
            expect('The next request includes this conversation.')
            expect('ready')
            enter('How did it go?')
            expect('FALCON153')
            expect('ready')
            path, auth, req = requests[-1]
            assert auth == 'Bearer inline-secret' and path == '/v1/chat/completions'
            assert 'FALCON153' in str(req['messages']) and 'inline-secret' not in str(req)
            enter('/compact')
            expect('Conversation compacted.')
            expect('ready')
            enter('/connect ' + url + ' chat -')
            expect('The next request includes this conversation.')
            expect('ready')
            if model_path:
                enter('/local')
                expect('Conversation retained.')
                expect('| idle')
                local_prompt('Repeat just the MARK code from the summary.')
            enter('What now?')
            expect('FALCON153')
            expect('ready')
            assert requests[-1][1] is None
            assert 'summary MARK838' in str(requests[-1][2]['messages'])
            if model_path:
                assert 'MARK838' in requests[-1][2]['messages'][-2]['content']
            if model_path:
                enter('/save')
                expect('saved session', 60)
                expect('ready')
                enter('Did you save?')
                expect('FALCON153')
                expect('ready')
            enter('/new')
            if model_path:
                expect('Save current session?')
                enter('n')
            expect('New API conversation.')
            expect('ready')
            enter('Fresh prompt')
            expect('FALCON153')
            expect('ready')
            assert len(requests[-1][2]['messages']) == 2
            enter('/quit')
            if model_path:
                expect('Save current session?')
                enter('n')
            deadline = time.monotonic() + 10
            while proc.poll() is None and time.monotonic() < deadline:
                if select.select([master], [], [], 0.1)[0]:
                    try:
                        data = os.read(master, 16384)
                    except OSError:
                        break
                    if not data:
                        break
                    buf += data
            assert proc.poll() is not None or len(buf) < 0x10000, buf[-500:]
            assert proc.wait(timeout=5) == 0, buf[-500:]
            for path in Path(tmp).rglob('*'):
                if path.is_file():
                    assert b'inline-secret' not in path.read_bytes(), path
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=8)
            os.close(master)
        print('interactive API' + (' / local / API' if model_path else '') + ' OK')


if __name__ == '__main__':
    test_cases()
    interactive(os.getenv('DS4_AGENT_LOCAL_MODEL'))
