"""Rebuild the journal figures from the accompanying data tables. Python 3, matplotlib, numpy."""
import csv, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
out=root.parent/'figures'
out.mkdir(parents=True,exist_ok=True)
def load(name):
 with open(root/(name+'.csv')) as f:return list(csv.DictReader(f))
a,b,c,slate='#006F69','#C45322','#294C7E','#465467'
ink='#172F43'; light='#dce4e8'
plt.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#8696A3','axes.linewidth':.6,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.8,'ytick.major.size':2.8,'text.color':ink,'legend.frameon':False,'legend.fontsize':8,'axes.titlesize':9.2,'axes.titleweight':'bold','axes.titlepad':9,'axes.axisbelow':True,'lines.linewidth':1.55})
def title(ax,letter,label):
 ax.set_title(letter+'   '+label,loc='left')
def save(fig,name):
 fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None});plt.close(fig)
def strips(ax,n):
 ax.set_ylim(n-.4,-.6);ax.spines['left'].set_visible(False);ax.grid(axis='x',color=light,lw=.6);ax.tick_params(axis='y',length=0)
for label in ['convection','fields']:
 conv=label=='convection'; arr=load(label)
 fig,axes=plt.subplots(1,2,figsize=(6.55,3.35 if conv else 3.04),sharey=True)
 fig.subplots_adjust(left=.245 if conv else .32,right=.98,wspace=.13,top=.81,bottom=.15)
 if conv:
  names=list(dict.fromkeys(r['program'] for r in arr))
  ylabels=['Base','Polymer','Noise A','Noise B','Reduced (20)','Extension (24)','Base + ext.','Polymer + ext.','Noise B + ext.']
  leg=['Clean training','Noise-matched training']
 else:
  names=list(dict.fromkeys(r['method'] for r in arr)); ylabels=['Fixed thresholds','Channel z-scores','R.m.s. levels','R.m.s. + moments','ResNet50, global','ResNet50, local','DINOv2, global','DINOv2, local'];leg=['Original fields','Rescaled fields']
 for j,ax in enumerate(axes):
  y=np.arange(len(names));strips(ax,len(names));ax.set_yticks(y,labels=ylabels)
  title(ax,'ab'[j],(['Rayleigh number','Prandtl number'] if conv else ['Six-class accuracy','Balanced binary accuracy'])[j])
  if conv:
   ax.set_xscale('log');ticks=[.05,.1,.2,.5,1,2,5] if not j else [.05,.1,.2,.5,1];ax.set_xticks(ticks,labels=[str(v) for v in ticks]);ax.set_xlim(.045,5.25 if not j else 1.08); ax.minorticks_off()
   ax.set_xlabel('Mean absolute error in log$_{10}$ units')
   ax.axhspan(3.55,4.45,color='#e6f4f1',zorder=-3)
  else:
   ax.set_xlim((10,102) if not j else (48,102));ax.set_xticks([20,40,60,80,100] if not j else [50,60,70,80,90,100]);ax.set_xlabel('Correct classifications (%)' if not j else 'Balanced accuracy (%)')
   ax.axhspan(1.55,3.45,color='#e6f4f1',zorder=-3)
  last=None
  for i,col in enumerate((b,a) if conv else (c,b)):
   if conv:
    row=[r for r in arr if r['training']==['Clean','Matched'][i] and r['target']==['Ra','Pr'][j] and r['noise_percent']=='10']
    x=[float(r['log10_mae']) for r in row];err=[float(r['se']) for r in row]
   else:
    row=[r for r in arr if r['condition']==['natural','gain_shift'][i]]
    x=[100*(int(r['six_correct'])/72 if not j else float(r['balanced_accuracy'])) for r in row];err=None
   if last is not None:
    for u,v,yi in zip(last,x,y):ax.plot([u,v],[yi-.09,yi+.09],color='#a1b1b8',lw=.8,zorder=1)
   ax.errorbar(x,y+[-.09,.09][i],xerr=err,fmt=['o','s'][i],markersize=4.2,mec='white',mew=.45,color=col,label=leg[i],lw=1,capsize=1.6,zorder=3)
   last=x
  if not j:
   for i in ([4] if conv else [2,3]):ax.get_yticklabels()[i].set_fontweight('bold')
 fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.56,1.035),ncol=2,handletextpad=.2)
 save(fig,label)
fig,axes=plt.subplots(1,2,figsize=(6.55,2.38),gridspec_kw={'width_ratios':[1.08,1]})
fig.subplots_adjust(wspace=.78,left=.175,right=.98,top=.87,bottom=.27)
for j,ax in enumerate(axes):
 if j==0:
  rows=[r for r in load('parameter_errors') if r['split']=='test'];labels=['Active fluid','Shear flow','Convection'];keys=['ratio','ratio_lo','ratio_hi']
  ax.set_xlim(0,1.05);ax.axvline(1,lw=.9,c=slate,ls='--');ax.set_xlabel('Test MSE ratio\n(final / starting program)');title(ax,'a','Parameter inference')
 else:
  rows=[r for r in load('gas') if r['split']=='test'];labels=['Formula','Calibrated','Full ridge','No exponent','Initial ridge'];keys=['mae','lo','hi'];ax.set_xscale('log');ax.set_xlim(.004,.4);ax.set_xticks([.005,.01,.03,.1,.3],labels=['.005','.01','.03','.1','.3']);ax.minorticks_off();ax.set_xlabel('Mean absolute error in $\\gamma$\n(five unseen gases)');title(ax,'b','Gas extrapolation')
 strips(ax,len(rows));ax.set_yticks(range(len(rows)),labels=labels)
 for i,r in enumerate(rows):
  m,l,h=[float(r[k]) for k in keys];ax.errorbar(m,i,xerr=[[m-l],[h-m]],fmt='o',ms=4.6,color=a if i==0 or not j else c,capsize=2,lw=1.25)
save(fig,'parameters')
fig,axes=plt.subplots(1,3,figsize=(6.65,2.62),sharey=True)
fig.subplots_adjust(left=.10,right=.99,top=.76,bottom=.25,wspace=.12)
for j,ax in enumerate(axes):
 title(ax,'abc'[j],['Reynolds','Schmidt','Prandtl'][j]);ax.set_yscale('log');ax.set_ylim(.0002,10);ax.minorticks_off();ax.grid(axis='y',color=light,lw=.6)
 ax.set_xticks(range(5),labels=['0','1','5','10','5*']);ax.set_xlabel('Added noise (%)'); ax.axvspan(3.52,4.37,color='#eef1f3',zorder=-2)
 rows=[r for r in load('decay') if r['parameter']==['Re','Sc','Pr'][j]]
 for k,(key,col,mark,lab) in enumerate(zip(['lap2_baseline','raw_1st_order','lag1_f74_76'],[b,c,a],'os^',['Laplacian fit','Same-frame budget','Lag-one budget'])):
  v=[float(r['log10_mae_'+key]) for r in rows];ax.plot(range(4),v[:4],'-'+mark,color=col,ms=4,label=lab);ax.plot(4,v[4],mark,color=col,ms=4)
axes[0].set_ylabel('Mean absolute log$_{10}$ error')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,1.035),ncol=3,handletextpad=.5,columnspacing=1.3)
save(fig,'decay')
fig,axes=plt.subplots(1,2,figsize=(6.6,2.93),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.13,right=.99,top=.84,bottom=.18,wspace=.32)
ax=axes[0];title(ax,'a','Variance predicted across 16 directions')
d=load('dense');systems=list(dict.fromkeys(r['system'] for r in d));m=list(dict.fromkeys(r['method'] for r in d))
y=np.array([[float(next(r for r in d if r['method']==n and r['system']==s)['total']) for s in systems] for n in m])
from matplotlib.colors import LinearSegmentedColormap
ax.imshow(y,cmap=LinearSegmentedColormap.from_list('green',['#eff5f5','#85c5bb','#075755']),vmin=0,vmax=1,aspect='auto')
ax.set_yticks(range(5),labels=['Settings','Final','Starting','Random','Pixels']);ax.set_xticks(range(3),labels=['Active fluid','Shear flow','Convection']);ax.tick_params(length=0)
for i in range(5):
 for j in range(3):ax.text(j,i,f'{y[i,j]:.0%}',ha='center',va='center',c='white' if y[i,j]>.69 else ink,weight='bold' if i==1 else 'normal')
ax=axes[1];title(ax,'b','One feature per direction');ax.plot([0,1],[0,1],ls='--',lw=1,c='#8999a6')
for s,name,m,col in zip(systems,['Active fluid','Shear flow','Convection'],'os^',[a,c,b]):
 rows=[r for r in load('sparse') if r['system']==s and r['k']=='1']
 x=[float(r['untrained random convolutions']) for r in rows];y=[float(r['final program']) for r in rows]
 assert np.all(np.array(y)>x)
 ax.scatter(x,y,s=23,marker=m,color=col,label=name,edgecolor='white',lw=.45,zorder=3)
ax.set_xlim(-.025,1.025);ax.set_ylim(-.025,1.025);ax.set_xticks([0,.25,.5,.75,1]);ax.set_yticks([0,.25,.5,.75,1]);ax.set_xlabel('Random feature $R^2$');ax.set_ylabel('Named measurement $R^2$');ax.legend(loc='lower right',fontsize=7.15,handlelength=1,handletextpad=.3,borderpad=.12)
save(fig,'walrus')
# Relative bias of adjacent-frame gradient products on a translating mode.
rows=load('motion')
fig,axes=plt.subplots(1,2,figsize=(6.55,2.77),sharey=True)
fig.subplots_adjust(left=.101,right=.98,top=.77,bottom=.18,wspace=.12)
for i,(ax,rho) in enumerate(zip(axes,[0,.75])):
 title(ax,'ab'[i],['Independent noise','Correlated noise ($r=0.75$)'][i])
 ax.set_xlim(-.15,4.14);ax.set_xticks(range(5));ax.set_xlabel('Displacement (pixels)')
 ax.set_ylim(-18.5,8.5);ax.set_yticks([-15,-10,-5,0,5])
 if i==0:ax.set_ylabel('Relative error (%)')
 ax.axhline(0,color='#94a4b0',lw=.8)
 ax.axhspan(-5.8058976,5.8058976,color='#e8f4f1',zorder=-5)
 x=np.linspace(0,4.14,250)
 for method,col,m in [('same',b,'s'),('cross',a,'o')]:
  data=[r for r in rows if float(r['correlation'])==rho and r['method']==method and int(r['shift_pixels'])<=4]
  bias=100*(.025/(2*np.pi/128))**2/(.5*(np.sin(6*np.pi/128)/(2*np.pi/128))**2)
  y=np.full_like(x,bias) if method=='same' else rho*bias+100*(np.cos(6*np.pi*x/128)-1)
  ax.plot(x,y,color=col,lw=1.35)
  ax.plot(range(5),[100*float(r['mean_error']) for r in data],ls='none',marker=m,mec='white',mew=.55,ms=5,color=col)
 d=float(data[0]['crossover_pixels'])
 ax.vlines(d,-18.5,-bias,color=slate,ls=(0,(3,2)),lw=.9)
 ax.text(d-.12,-13.6,f'{d:.2f} px',ha='right',color=ink,fontsize=8)
fig.legend([Line2D([],[],marker=m,color=col,lw=1.3,ms=4) for m,col in [('s',b),('o',a)]],
 ['Same-frame energy','Adjacent-frame product'],loc='upper center',ncol=2,bbox_to_anchor=(.52,1.04),columnspacing=2)
save(fig,'motion')
