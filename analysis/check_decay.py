"""Recompute the decay experiment independently from the analytic fields, using NumPy only."""
from pathlib import Path
import numpy as np
import csv
h=2*np.pi/128
t=np.arange(8)*.01
x,y=np.meshgrid(np.arange(128)*h,np.arange(128)*h,indexing='ij')
floor=1e-10
def derivative(z,i):return (np.roll(z,-1,i)-np.roll(z,1,i))/(2*h)
def lap(z):
 return sum((np.roll(z,-1,i)+np.roll(z,1,i)-2*z)/h**2 for i in [1,2])
def point(*zs):
 num=den=0.
 for z in zs:
  l=lap(z);g=.5*(l[:-1]+l[1:])
  num+=np.mean((np.diff(z,axis=0)/.01)*g);den+=np.mean(g*g)
 return max(num/(den+floor),floor)
def rate(q):
 e=.5*q.mean((1,2))
 return -np.dot(e-e.mean(),t-t.mean())/(np.sum((t-t.mean())**2)+1e-15)
def estimates(parameter,idx,value,sd,crop):
 k,l=((2,2) if parameter=='Re' else (1,3))
 v={'Re':value,'Sc':.08,'Pr':.10}[parameter]
 D=v if parameter=='Re' else v/value
 rng=np.random.default_rng({'Re':1000,'Sc':2000,'Pr':3000}[parameter]+idx)
 A=np.exp(-2*v*k*k*t[:,None,None])
 S=np.exp(-2*D*l*l*t[:,None,None])
 s=S*np.sin(l*x)*np.sin(l*y)
 u=A*np.sin(k*x)*np.cos(k*y);w=-A*np.cos(k*x)*np.sin(k*y)
 for z in (s,np.zeros_like(s),u,w):
  z+=rng.standard_normal(z.shape)*sd*(np.sqrt(np.mean(z**2))+1e-12)
 if crop:s,u,w=(z[:,32:96,32:96] for z in (s,u,w))
 def target(vis,diff):
  return 1/vis if parameter=='Re' else max(vis/diff,floor)
 lap_est=target(point(u,w),point(s))
 om=derivative(w,1)-derivative(u,2)
 gx,gy=(derivative(s,i) for i in [1,2])
 def fluct(f):return f-f.mean((1,2),keepdims=True)
 def coef(e,g):return max(rate(e)/max(g,floor),floor)
 same=target(coef(u*u+w*w,np.mean(om**2)+floor),coef(fluct(s)**2,np.mean(gx**2+gy**2)+floor))
 if crop:s,u,w,om,gx,gy=(z[:,8:-8,8:-8] for z in (s,u,w,om,gx,gy))
 cross=lambda z:z[:-1]*z[1:]
 sp=fluct(s);g=cross(gx)+cross(gy)
 nu=coef(u**2+w**2,cross(om).mean())
 if parameter=='Pr' and not crop:
  phase=np.linspace(0,np.pi,128);psi=np.sin(phase)**2
  p2=.5*np.cos(2*phase)
  den=np.mean(g*psi)-.5*np.mean(p2*cross(sp))
  if den<=.1*np.mean(g*psi):den=np.mean(g*psi)
  diff=coef(psi*sp**2,den)
 else:diff=coef(sp**2,g.mean())
 return np.abs(np.log10([lap_est,same,target(nu,diff)])-np.log10(1/value if parameter=='Re' else value))
def check():
 worst=0.
 with Path(__file__).with_name('decay.csv').open() as f:
  for row in csv.DictReader(f):
   p=row['parameter'];lo,hi={'Re':(.015,.25),'Sc':(.25,16),'Pr':(.2,20)}[p]
   errors=[estimates(p,i,v,float(row['noise_pct'])/100,row['partial_crop']=='True') for i,v in enumerate(np.geomspace(lo,hi,25))]
   actual=np.mean(errors,axis=0);expected=[float(val) for key,val in row.items() if key.startswith('log10_mae')]
   worst=max(worst,max(abs(actual-expected)))
   np.testing.assert_allclose(actual,expected,rtol=0,atol=.0000051)
 print('All 45 reported means reproduced across 375 evaluations. Maximum absolute difference',worst)
if __name__=='__main__':check()
