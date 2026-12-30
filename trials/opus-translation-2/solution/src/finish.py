# guarantee one nonempty line per input
import sys
h=open(sys.argv[1],encoding='utf-8',errors='replace',newline='\n').read().split('\n')[:-1]; s=open(sys.argv[2],encoding='utf-8',errors='replace',newline='\n').read().split('\n')
if s and s[-1]=='': s=s[:-1]
assert len(h)==len(s),(len(h),len(s))
with open(sys.argv[3],'w',encoding='utf-8',newline='\n') as f:
    for a,b in zip(h,s): f.write((' '.join(a.split()) or ' '.join(b.split()) or '.')+'\n')
