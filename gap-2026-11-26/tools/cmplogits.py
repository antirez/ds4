import json,sys,math
a=json.load(open(sys.argv[1]))['logits']; b=json.load(open(sys.argv[2]))['logits']
d=[x-y for x,y in zip(a,b)]; n=len(a)
print('max_abs %.4g rms %.4g argmax %d/%d nonzero %d' % (max(map(abs,d)), math.sqrt(sum(x*x for x in d)/n), max(range(n),key=a.__getitem__), max(range(n),key=b.__getitem__), sum(1 for x in d if x)))
