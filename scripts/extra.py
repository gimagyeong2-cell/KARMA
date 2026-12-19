import sys, json, os
sys.argv = ['karma_exp.py', 'search', '--work', '/workspace', '--out', '/workspace/results_full']
src = open('/workspace/karma_exp.py', encoding='utf-8').read()
exec(src[:src.rindex("{'check': check")])
cfg = json.load(open(CFG)); learn, hold = learn_hold()
def go(kind, lr, m, al, sd):
    name = f'{kind}_lr{lr:g}_lam{m:g}_alpha{al:g}_seed{sd}'; od = f'{a.out}/search/extra_{name}'
    r = fit(kind, cfg, learn, hold, od, SHORT, SHORT, 10, lr=lr, lam=m, alpha=al, seed=sd)[-1]
    for p in ('last.pt', 'best.pt'): os.remove(f'{od}/{p}')
    print(f'### {name}: {r[1]:.2f}px, IoU {r[2]:.3f}', flush=True); return r[1]
BASE, NOISE = 26.947, 0.107
x = go('ou', 1., 4., 2., 0)
if BASE - x > NOISE: go('ou', 1., 8., 2., 0)
x = go('ou', 1., 2., 4., 0)
if BASE - x > NOISE: go('ou', 1., 2., 8., 0)
go('ou', 1., 2., 2., 1); go('ou', 1., 2., 0., 1); go('diffmot', 4., 1., 1., 0)
print('### extra done', flush=True)
