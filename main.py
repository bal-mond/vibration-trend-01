import json,os
f=os.listdir('/input')[0]
t,v=json.load(open('/input/'+f)).values()
s=sorted(v)
r=[b/a for a,b in zip(s,s[1:])]
g=max(r);k=r.index(g)
if g>1.5 and s[k]<=.25:
 h=s[k]*g**.5
 z=list(zip(t,v));t=[a for a,b in z if b>h];v=[b for a,b in z if b>h]
m=lambda a:sorted(a)[len(a)//2]
L='no_change';o=None
n=len(v)
if n<15 or t[-1]-t[0]<14:L='insufficient_data'
else:
 A=[m(v[j:j+9])for j in range(n)]
 b=m(v[:max(6,n//5)])
 i=next((j for j in range(6,n)if A[j]>b*1.16),-1)
 if i>=0:
  w=A[max(0,i-25):i-5]
  if len(w)>3:
   b=m(w);i=next((j for j in range(6,n)if A[j]>b*1.16),-1)
 if i>=0:
  p=n-i
  if p<7 or t[-1]-t[i]<14:
   q=sum(x>b*1.28 for x in v[i:])
   L='insufficient_data' if q>1 and m(v[-3:])>b*1.16 else 'no_change'
  else:
   e=m(v[-5:]);pk=max(A[i:])
   if e<b*1.49 and pk>e*1.28:L='spike_recovery'
   elif e<b*1.13:L='no_change'
   else:
    z=p//3 or 1
    L='sustained_rise' if e>m(A[i+z:i+2*z])*1.16 else 'step_stable'
   if L!='no_change':o=t[i+4]
json.dump({'label':L,'onset_time':o},open('/output/'+f[:-3]+'.out','w'))
