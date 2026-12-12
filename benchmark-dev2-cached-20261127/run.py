import pathlib,subprocess,json,os,csv,statistics
out=pathlib.Path('benchmark-dev2-cached-20261127'); params=pathlib.Path('/sys/module/asahi/parameters')
keys=['dev_user_memattr','dev_memattr_tgid']; original={k:(params/k).read_text().strip() for k in keys}
(out/'original.json').write_text(json.dumps(original))
def setp(k,v): (params/k).write_text(str(v))
def run(mode,ctx,r):
 d=out/f'{ctx}-{r}-{mode}'; d.mkdir(exist_ok=True)
 args=['./ds4-bench','--backend','vulkan','-m','gguf/Qwen3.8-Flash-Next-Q2.gguf','--prompt-file','/run/media/dante/X10/ds4-profiles/2026-11-24-m1-max/m1max-q2/corpus.txt','--ctx-start',str(ctx),'--ctx-max',str(ctx),'--ctx-alloc',str(ctx+129),'--prefill-chunk','1024','--gen-tokens','128','--teacher-forced-decode','--power','100','--csv',str(d/'timings.csv'),'--dump-frontier-logits-dir',str(d)]
 if mode=='cached':
  args=['sh','-c','echo $$ > /sys/module/asahi/parameters/dev_memattr_tgid && echo 0 > /sys/module/asahi/parameters/dev_user_memattr && exec "$@"','sh']+args
 with (d/'run.log').open('w') as f:
  try: subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
  finally:
   setp('dev_user_memattr',2); setp('dev_memattr_tgid',0)
 row=next(csv.DictReader((d/'timings.csv').open())); print(ctx,r,mode,row,flush=True)
 return d,row
try:
 assert original=={'dev_user_memattr':'2','dev_memattr_tgid':'0'},original
 results=[]
 for ctx in (2048,8192):
  for r in range(1,4):
   pair={}
   for mode in (('stock','cached') if r%2 else ('cached','stock')):
    d,row=run(mode,ctx,r); pair[mode]=d
    results.append(dict(context=ctx,repeat=r,mode=mode,**row))
    (out/'results.json').write_text(json.dumps(results,indent=2))
   a=next(pair['stock'].glob('*.logits.json')); b=next(pair['cached'].glob('*.logits.json'))
   equal=a.read_bytes()==b.read_bytes()
   print('FRONTIER EXACT MATCH',ctx,r,equal,flush=True)
   if not equal: raise RuntimeError('Cached mappings changed logits; stopping experiment')
finally:
 for k,v in original.items(): setp(k,v)
 print('Original memory settings restored',flush=True)
