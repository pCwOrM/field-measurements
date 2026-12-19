"""Repeat the 10% noise comparison with read-out exclusions. No random split of test clips."""
from pathlib import Path
import argparse, csv, time, sys
import numpy as np


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,help='Optional validation checkout for the original reference solver')
    parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--draws',type=int,default=5)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.repo:
        sys.path.insert(0,str(args.repo.resolve()/'real_pde_the_well_eval'))
        import run_the_well_noise_eval as w
    else:
        import dual as w
    start=time.monotonic()
    seeds=[0]+list(range(202610,202611+args.draws))
    d={seed:dict(np.load(args.features/f'features_{seed}.npz')) for seed in seeds}
    for seed,tab in d.items():
        assert int(tab['seed'])==seed and tab['base'].shape==(63,1102)
        assert all(np.array_equal(tab[k],d[0][k]) for k in ('ra','pr','traj'))
        tab['reduced']=np.delete(tab['extension'],[0,4,6,10],axis=1)
        assert tab['reduced'].shape==(63,20)
    ra,pr,traj=(d[0][k] for k in ('ra','pr','traj'))
    pair=np.unique(np.stack((ra,pr),1),axis=0,return_inverse=True)[1].reshape(-1)
    assert len(np.unique(pair))==21 and all(np.array_equal(pair[traj==k],np.arange(21)) for k in range(3))
    test=traj==2
    train=traj<2
    protocols={'familiar':np.zeros_like(pair),'pair':pair,'Rayleigh level':ra,'Prandtl level':pr}
    rows=[]
    # Fit with clips 0 and 1 only. Use the same 21 third trajectories in every comparison.
    for split,groups in protocols.items():
        for group in np.unique(groups):
            te=test & (groups==group)
            tr=train.copy() if split=='familiar' else train & (groups!=group)
            assert not (te & tr).any()
            if split!='familiar': assert not set(pair[tr]).intersection(pair[te])
            if split=='pair':assert tr.sum()==40 and te.sum()==1
            if split=='Rayleigh level':assert tr.sum()==28 and te.sum()==7
            if split=='Prandtl level':assert tr.sum()==36 and te.sum()==3
            for key,number in [('base',1102),('reduced',20)]:
                for target,values in [('Ra',ra),('Pr',pr)]:
                    y=np.log10(values)
                    for fitseed in seeds:
                        x=d[fitseed][key]
                        weights,mu,sd,ym,alpha=w._fit_nested_ridge(x[tr],y[tr])
                        for seed in ([fitseed] if fitseed else seeds):
                            pred=w._predict_ridge(d[seed][key][te],weights,mu,sd,ym)
                            assert np.isfinite(pred).all()
                            for i,p in zip(np.flatnonzero(te),pred):
                                rows.append(dict(split=split,measurements=number,target=target,
                                    calibration='matched' if fitseed else 'clean',seed=seed,
                                    Ra=int(ra[i]),Pr=pr[i],n_train=int(tr.sum()),alpha=float(alpha),
                                    truth=float(y[i]),prediction=float(p),absolute_error=abs(float(p-y[i]))))
        print(split,round(time.monotonic()-start,2),'s',flush=True)
    write_csv(args.out/'predictions.csv',rows)
    keys=('split','target','calibration','measurements')
    buckets={}
    for r in rows:
        k=tuple(r[n] for n in keys)+(r['seed'],)
        buckets.setdefault(k,[]).append(r['absolute_error'])
    assert all(len(v)==21 for v in buckets.values())
    drawrows=[dict(zip(keys+('seed',),k),mae=float(np.mean(v))) for k,v in sorted(buckets.items())]
    write_csv(args.out/'by_draw.csv',drawrows)
    lookup={k:float(np.mean(v)) for k,v in buckets.items()}
    for k in sorted(lookup):
        if k[-1]==202610 and k[0]=='familiar': print('original seed',k[1:4],round(lookup[k],6))
    summary=[]
    for k in sorted(set(k[:-1] for k in buckets)):
        vals=[lookup[k+(seed,)] for seed in seeds[2:]]
        if not vals:continue
        row=dict(zip(keys,k),n_draws=len(vals),mean_mae=np.mean(vals),min_mae=min(vals),max_mae=max(vals))
        summary.append(row)
        print(k,'%.4f [%.4f, %.4f]'%(row['mean_mae'],row['min_mae'],row['max_mae']))
    if summary:write_csv(args.out/'summary.csv',summary)
    print('Elapsed',round(time.monotonic()-start,2),'s')
if __name__=='__main__':main()
