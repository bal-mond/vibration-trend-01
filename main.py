from glob import glob
import json
M=lambda a:sorted(a)[len(a)//2]
f=glob('/input/*.in')[0]
t,v=json.load(open(f)).values()
m=M(v);T,V=zip(*[z for z in zip(t,v)if z[1]>m/3]);n=len(V);c=4
if n>14 and T[-1]-T[0]>=14:
 S=[M(V[i:i+15])for i in range(n)];b=M(S[:n//4]);j=0
 while j<n and S[j]<=1.2*b:j+=1
 if j==n:c=3
 else:
  o=j+7
  if n-o<7:c=4
  else:
   p=V[o:];q=len(p);a=M(p[:q//2]);e=M(p[q//2:]);k=max(S[o:])
   c=2 if k>1.3*e and e<2*b else e>1.2*a
json.dump({'label':'step_stable sustained_rise spike_recovery no_change insufficient_data'.split()[c],'onset_time':T[o]if c<3 else None},open('/output/'+f[7:-3]+'.out','w'))
