"""names.py FILE.py -- does it compile, and is every name it reads bound somewhere? (hands.c calls it behind a change, before 'finish' is taken)"""
import ast
import builtins
import sys

src = open(sys.argv[1], encoding='utf8', errors='replace').read()
try:
    tree = ast.parse(src, sys.argv[1])
    compile(tree, sys.argv[1], 'exec', dont_inherit=True)
except (SyntaxError, ValueError) as e:
    print('line %s: %s' % (getattr(e, 'lineno', '?'), getattr(e, 'msg', e)))
    if getattr(e, 'text', None):
        print('   ', e.text.rstrip())
    raise SystemExit(1)
bound = set(dir(builtins)) | {'__file__', '__name__', '__doc__', '__spec__', '__path__', '__package__', '__loader__', '__builtins__', '__class__', '__annotations__', '__qualname__', '__module__', 'WindowsError', 'reveal_type'}
star = False
for n in ast.walk(tree):
    if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
        bound.add(n.id)
    elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        bound.add(n.name)
    elif isinstance(n, ast.arg):
        bound.add(n.arg)
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            star |= a.name == '*'
            bound.add((a.asname or a.name).split('.')[0])
    elif isinstance(n, ast.ExceptHandler) and n.name:
        bound.add(n.name)
    elif isinstance(n, (ast.Global, ast.Nonlocal)):
        bound.update(n.names)
    elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
        bound.add(n.name)
    elif isinstance(n, ast.MatchMapping) and n.rest:
        bound.add(n.rest)
    elif type(n).__name__ in ('TypeVar', 'ParamSpec', 'TypeVarTuple'):
        bound.add(n.name)
bad = 0
if not star and 'exec(' not in src and 'globals()' not in src:
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound:
            bad += 1
            if bad < 6:
                print('line %d: %s is not defined: %s' % (n.lineno, n.id, src.splitlines()[n.lineno - 1].strip()[:120]))
raise SystemExit(bad > 0)
