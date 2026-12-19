"""Two-frame gradient energy under motion and correlated measurement noise."""
from pathlib import Path
import csv
import numpy as np

def grad(x, h):
    return np.stack([(np.roll(x,-1,axis=i)-np.roll(x,1,axis=i))/(2*h) for i in [-2,-1]],axis=-3)

def run():
    n, draws, k = 128, 256, 3
    h = 2*np.pi/n
    x,y = np.meshgrid(h*np.arange(n),h*np.arange(n),indexing='ij')
    clean = np.sin(k*x)*np.sin(k*y)
    u = grad(clean,h)
    energy = (np.sin(k*h)/h)**2/2
    np.testing.assert_allclose(np.sum(u*u)/n**2, energy)
    sigma = 0.05*np.sqrt(np.mean(clean**2))
    ratio = (sigma/h)**2/energy
    rng = np.random.default_rng(20261217)
    # Reuse the same standard normal pairs across all contrasts.
    rows = []
    errors = {(r,d):[] for r in [0.,.75] for d in range(7)}
    for start in range(0,draws,8):
        a,b = rng.normal(size=(2,8,n,n))
        first = grad(clean+sigma*a,h)
        for r in (0.,.75):
            eps = sigma*(r*a+np.sqrt(1-r*r)*b)
            for d in range(7):
                second = grad(np.roll(clean,d,axis=0)+eps,h)
                e = (first**2+second**2).sum((1,2,3))/(2*n*n*energy)-1
                c = (first*second).sum((1,2,3))/(n*n*energy)-1
                errors[r,d].extend(zip(e,c))
    for (r,d), pair in errors.items():
        p = np.array(pair)
        prediction = [ratio, np.cos(k*d*h)-1+r*ratio]
        for j,method in enumerate(['same','cross']):
            v = p[:,j]
            se = v.std(ddof=1)/np.sqrt(draws)
            assert abs(v.mean()-prediction[j]) < 5*se
            rows.append(dict(correlation=r,shift_pixels=d,method=method,pairs=draws,
                expected_bias=prediction[j],mean_error=v.mean(),se=se,
                mean_absolute_error=np.abs(v).mean(),q025=np.quantile(v,.025),q975=np.quantile(v,.975),
                crossover_pixels=np.arccos(1-(1+r)*ratio)/(k*h)))
    return rows

if __name__ == '__main__':
    import sys
    rows=run()
    csv_path = Path(__file__).with_name('motion.csv')
    if '--check' in sys.argv:
        stored = list(csv.DictReader(csv_path.open(encoding='utf-8')))
        assert len(stored) == len(rows), (len(stored), len(rows))
        for s, r in zip(stored, rows):
            for k in ('expected_bias', 'mean_error', 'se', 'mean_absolute_error', 'crossover_pixels'):
                assert abs(float(s[k]) - float(r[k])) < 1e-12, (k, s[k], r[k])
        print('motion.csv verified against fresh 256-pair simulation within 1e-12.')
    else:
        with csv_path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for r in rows:
        if r['method']=='cross':
            print('r={correlation:.2f}  shift={shift_pixels}  bias={mean_error:.5f}  MAE={mean_absolute_error:.5f}  crossover={crossover_pixels:.3f}'.format(**r))
