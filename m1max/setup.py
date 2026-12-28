"""Fetch the model pack for m1max/, the image encoder with it, check every file, say how to start. Run it again after an interruption: it goes on where it stopped.
make deepseek-setup    build the programs, then fetch and check the pack
make deepseek-plan     only say what is missing
DEEPSEEK_MODEL_DIR     another place for the pack than models/deepseek_1214"""
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = HERE.parent / 'models/deepseek_1214'   # where the programs look
PACK = Path(os.environ.get('DEEPSEEK_MODEL_DIR') or HOME).expanduser().resolve()
HUB = 'https://huggingface.co/ivp5/DeepSeek-V4.1-Flash-1214-ds4m1/resolve/main/'
FILES = [(l.split()[2], int(l.split()[1]), l.split()[0]) for l in (HERE / 'MANIFEST').read_text().splitlines()]
DONE = PACK / '.checked'   # what has been checked once: name, size, time of the last change, SHA-256
AT_ONCE = 4


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def stamp(p):
    s = p.stat()
    return '%d %d' % (s.st_size, s.st_mtime_ns)


def main(again=False):
    checked = {}
    for l in DONE.read_text().splitlines() if DONE.exists() else []:
        w = l.split()
        if len(w) == 4 and len(w[3]) == 64:   # an older line without the SHA-256 is checked once more
            checked[w[0]] = ' '.join(w[1:])
    sums = {name: sha for name, _, sha in FILES}
    old = lambda name: name in checked and checked[name].startswith(stamp(PACK / name) + ' ') and not checked[name].endswith(sums[name])   # whole, but of an earlier version of the pack
    here = lambda name, size: (PACK / name).exists() and (PACK / name).stat().st_size == size and not old(name)
    part = lambda name: PACK / (name + '.part')
    have = lambda name: part(name).stat().st_size if part(name).exists() else 0
    todo = [f for f in FILES if not here(f[0], f[1])]
    left = sum(size - min(have(name), size) for name, size, _ in todo)
    disk = next(p for p in (PACK, *PACK.parents) if p.exists())
    free = shutil.disk_usage(disk).free
    print('The pack: %s\n%d of %d files are here, %.1f GB to fetch, %.1f GB free.' % (PACK, len(FILES) - len(todo), len(FILES), left / 1e9, free / 1e9), flush=True)
    if 'plan' in sys.argv[1:]:
        for name, size, _ in todo:
            print('%14d  %s' % (size, name))
        return 0
    if left + 4e9 > free:
        print('There is not enough room: %.1f GB are needed. Another disk: DEEPSEEK_MODEL_DIR=/Volumes/... make deepseek-setup' % ((left + 4e9) / 1e9))
        return 1
    PACK.mkdir(parents=True, exist_ok=True)
    names = {name: (size, sha) for name, size, sha in FILES}
    staged = {name for name, _, _ in todo}
    wait, runs, bad, told = [f[0] for f in todo], {}, [], 0.
    start, began = left, time.time()
    while wait or runs:
        while wait and len(runs) < AT_ONCE:
            name = wait.pop(0)
            part(name).parent.mkdir(parents=True, exist_ok=True)
            if have(name) > names[name][0]:
                part(name).unlink()
            if have(name) < names[name][0]:
                runs[name] = subprocess.Popen(['curl', '-q', '-fsSL', '--retry', '20', '--retry-delay', '3', '--retry-connrefused', '-C', '-', '-o', str(part(name)), HUB + name])
        time.sleep(.5)
        for name, p in list(runs.items()):
            if p.poll() is None:
                continue
            del runs[name]
            if have(name) != names[name][0]:
                bad.append(name)
                print('\ncurl ended with %d: %s. Run the setup again, it goes on from here.' % (p.returncode, name))
        now = time.time()
        if now - told > 2 or not runs and not wait:
            told = now
            left = sum(names[f[0]][0] - (names[f[0]][0] if here(f[0], f[1]) else min(have(f[0]), f[1])) for f in todo)
            rate = (start - left) / max(1, now - began)
            print('\r%.1f GB to go, %.0f MB/s, %s   ' % (left / 1e9, rate / 1e6, '%d min' % (left / rate / 60 + 1) if rate else '...'), end='', flush=True)
    print()
    if bad:
        return 1
    new = [f for f in FILES if f[0] in staged or checked.get(f[0]) != stamp(PACK / f[0]) + ' ' + f[2]]
    for i, (name, size, sha) in enumerate(new):
        print('\rChecking %d of %d files   ' % (i + 1, len(new)), end='', flush=True)
        source = part(name) if name in staged else PACK / name
        actual = digest(source)
        if name not in staged:
            checked[name] = stamp(source) + ' ' + actual
        if actual != sha:
            if name in staged:
                source.unlink()  # Only the incomplete download. Keep the working file.
            bad.append(name)
    # Leave every installed file in place on a failed download or checksum.
    if not bad:
        for name, _, sha in todo:
            part(name).replace(PACK / name)
            checked[name] = stamp(PACK / name) + ' ' + sha
    if new:
        DONE.write_text(''.join('%s %s\n' % x for x in checked.items()))
    if bad and not again:
        print('\n%d files are of an earlier version of the pack or were damaged; they are fetched anew.' % len(bad), flush=True)
        return main(True)
    if bad:
        print('\nThese files still do not have the published SHA-256: %s. Run the setup again later.' % ', '.join(bad))
        return 1
    if HOME.resolve() != PACK:   # a link leads the programs to it
        if HOME.exists() and not HOME.is_symlink():
            print('\n%s holds another copy and the programs use that one. Move it away and run the setup again.' % HOME)
            return 1
        HOME.parent.mkdir(exist_ok=True)
        HOME.unlink(missing_ok=True)
        HOME.symlink_to(PACK)
    print('\nAll %d files are whole. In the directory of a project:\n\n    %s\n\nAs a server for other programs:\n\n    %s --port 8000' % (len(FILES), HERE / 'ds4-agent', HERE / 'ds4-server'))
    return 0


try:
    sys.exit(main())
except KeyboardInterrupt:
    print('\nStopped. Run the setup again, it goes on from here.')
    sys.exit(130)
