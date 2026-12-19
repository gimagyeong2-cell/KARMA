"""KARMA 논문용 그림과 표. 사용법: python make_figures.py KARMA_results_final.zip
점수는 모두 실험이 저장한 zip에서 바로 읽는다 (손으로 적은 점수 없음)."""
import csv, io, json, os, sys, zipfile
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = os.path.dirname(os.path.abspath(__file__)); Z = zipfile.ZipFile(sys.argv[1]); SEEDS = (0, 1, 2); G = np.arange(1, 17)
rd = lambda p: Z.read('results_final/' + p).decode('utf-8-sig')
VAL = {k: np.array([json.loads(rd(f'seed{s}/{k}/val.json'))['score'] for s in SEEDS]) for k in ('diffmot', 'none', 'cv', 'ou')}   # (시드, [px, IoU], g)
HIS = {k: np.array([np.loadtxt(io.StringIO(rd(f'seed{s}/{k}/history.csv')), delimiter=',', skiprows=1) for s in SEEDS]) for k in VAL}
rows = list(csv.reader(io.StringIO(rd('results.csv')))); pick = lambda n, m: np.array([float(x) for x in next(r for r in rows if r[0].startswith(n) and '학습 없음' in r[0] and r[3] == m)[5:]])
for n, k in (('마지막 위치', 'a_none'), ('칼만+등속', 'a_cv'), ('칼만+OU', 'a_ou')): VAL[k] = np.array([[pick(n, '중심오차px'), pick(n, 'IoU')]])

plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8.5,
    'pdf.fonttype': 42, 'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'xtick.major.width': .8, 'ytick.major.width': .8, 'xtick.major.size': 3, 'ytick.major.size': 3})
INK, GREY = '#1a1a1a', '#8a8a8a'
ST = {  # 이름, 색, 선, 표식: 색을 못 구분해도 선과 표식으로 알 수 있게 한다
 'diffmot': ('DiffMOT', '#d1495b', '-', 's'), 'none': ('Ours w/o anchor', '#8e6bbf', (0, (1, 1)), '^'), 'cv': ('Ours w/ CV anchor', '#2a9d8f', (0, (4, 1.5)), 'D'), 'ou': ('KARMA (ours)', '#0b5fa5', '-', 'o')}
AN = {'a_none': ('Last position', (0, (1, 1.6))), 'a_cv': ('Kalman + CV', (0, (5, 2))), 'a_ou': ('Kalman + OU', '-')}
LW = 1.25; ME = {'ou': (0, 3), 'cv': (1, 3), 'none': (2, 3), 'diffmot': (0, 3)}   # 표식을 서로 다른 g에 찍는다
def save(fig, name):
    for e in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'{name}.{e}'), dpi=600)
    plt.close(fig)
def grid(ax, axis='y'): ax.grid(axis=axis, color='#e4e4e4', lw=.6)
def handle(k): n, c, l, m = ST[k]; return Line2D([], [], color=c, ls=l, lw=LW, marker=m, ms=3.8, mec='white', mew=.4, label=n)

# ---- Fig. 1: 가림 길이별 성능. 겹치는 선은 (d)에서 KARMA와의 차이로 확대한다 ----
fig, ax = plt.subplots(2, 2, figsize=(6.875, 5.1)); ax = ax.ravel()
def line(a, k, y, sd=None):
    n, c, l, m = ST[k]
    if sd is not None: a.fill_between(G, y - sd, y + sd, color=c, alpha=.13, lw=0)
    a.plot(G, y, color=c, ls=l, lw=LW, marker=m, ms=3.8, mec='white', mew=.4, markevery=ME[k], zorder=5)
for q in (0, 1):
    for k in ('a_ou', 'a_cv'): ax[q].plot(G, VAL[k][0, q], color=GREY, ls=AN[k][1], lw=.9)
    for k in ST: line(ax[q], k, VAL[k][:, q].mean(0))
base, our = VAL['diffmot'][:, 0].mean(0), VAL['ou'][:, 0]
for k in ('none', 'cv', 'ou'): line(ax[2], k, 100 * (1 - VAL[k][:, 0].mean(0) / base))
ax[2].axhline(0, color=ST['diffmot'][1], lw=LW); ax[2].text(16, -.5, 'DiffMOT', color=INK, ha='right', va='top', fontsize=8.5)
for k in ('diffmot', 'none', 'cv'): e = VAL[k][:, 0] - our; line(ax[3], k, e.mean(0), e.std(0, ddof=1))
ax[3].axhline(0, color=ST['ou'][1], lw=LW); ax[3].text(16, -.04, 'KARMA', color=INK, ha='right', va='top', fontsize=8.5)
ax[0].set(ylabel='Center error (px)', ylim=(0, 62)); ax[1].set(ylabel='IoU', ylim=(.2, .9)); ax[2].set(ylabel='Error reduction vs. DiffMOT (%)', ylim=(-10, 15)); ax[3].set(ylabel='Extra error vs. KARMA (px)', ylim=(-.4, 1.9))
for a, t in zip(ax, (r'(a) Center error $\downarrow$', r'(b) IoU $\uparrow$', r'(c) Relative gain $\uparrow$', r'(d) Zoomed difference to KARMA $\downarrow$')):
    a.set_title(t, loc='left', pad=5); a.set_xlabel('Occlusion length $g$ (frames)'); a.set_xticks([1, 4, 7, 10, 13, 16]); a.set_xlim(.5, 16.4); grid(a)
fig.legend(handles=[handle(k) for k in ('ou', 'cv', 'none', 'diffmot')], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5, 1.005), columnspacing=1.8, handlelength=2.8)
fig.legend(handles=[Line2D([], [], color=GREY, ls=AN[k][1], lw=.9, label=AN[k][0] + ' (no learning)') for k in ('a_ou', 'a_cv')], loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, .97), columnspacing=1.8, handlelength=2.8)
fig.tight_layout(rect=(0, 0, 1, .915), w_pad=1.6, h_pad=1.2, pad=.3); save(fig, 'fig1_occlusion_length')

# ---- Fig. 2: 구성 요소 비교. (b)는 우리 모델 셋만 확대 ----
fig, ax = plt.subplots(2, 1, figsize=(3.25, 3.0), gridspec_kw={'height_ratios': [4, 3]}); K2 = ('ou', 'cv', 'none', 'diffmot')
for a, ks, lim, tk, t in ((ax[0], K2, (22.6, 26.5), (23, 24, 25, 26), '(a) All trained models'), (ax[1], K2[:3], (22.78, 23.68), (22.8, 23, 23.2, 23.4, 23.6), '(b) Zoom on our variants')):
    for y, k in enumerate(ks):
        v = VAL[k][:, 0].mean(1); mu, sd, c = v.mean(), v.std(ddof=1), ST[k][1]
        a.errorbar(mu, y + .17, xerr=sd, color=c, lw=1.1, capsize=2.5, capthick=1.1); a.plot([mu, mu], [y + .05, y + .29], color=c, lw=1.5, solid_capstyle='butt')
        a.scatter(v, [y - .17] * 3, s=13, marker=ST[k][3], facecolor='white', edgecolor=c, lw=.9, zorder=4)
        a.text(1.03, y, f'{mu:.2f} ± {sd:.2f}', transform=a.get_yaxis_transform(), va='center', fontsize=8.5, weight='bold' if k == 'ou' else 'normal')
    a.set_yticks(range(len(ks)), [ST[k][0] for k in ks]); a.get_yticklabels()[0].set_weight('bold'); a.set(ylim=(len(ks) - .5, -.5), xlim=lim); a.set_xticks(tk); a.tick_params(axis='y', length=0, labelsize=8.5); a.set_title(t, loc='left', pad=4, fontsize=9); grid(a, 'x')
ax[1].set_xlabel(r'Mean center error (px) $\downarrow$'); fig.subplots_adjust(left=.335, right=.765, bottom=.14, top=.935, hspace=.55); save(fig, 'fig2_ablation')

# ---- Fig. 3: 학습 안정성. 겹치지 않게 모델별 칸으로 나눈다 ----
fig = plt.figure(figsize=(6.875, 4.8)); gs = fig.add_gridspec(2, 6); ax = [fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:])] + [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(3)]
for k, (n, c, l, m) in ST.items():
    e, y = HIS[k][0, :, 0], HIS[k][..., 1]; b = y.argmin(1); own = ax[0] if k == 'diffmot' else ax[2 + ('ou', 'cv', 'none').index(k)]
    for q in SEEDS: own.plot(e, y[q], color=c, lw=.7, alpha=.5)
    ax[0].plot(e, np.exp(np.log(y).mean(0)), color=c, ls=l, lw=LW, zorder=5)
    if k != 'diffmot': ax[1].plot(e, y.mean(0), color=c, ls=l, lw=LW); own.plot(e, y.mean(0), color=c, lw=LW + .15, zorder=5)
    own.scatter(e[b], y[np.arange(3), b], marker='*', s=42, color=c, edgecolor=INK, lw=.5, zorder=8)
ax[0].set_yscale('log'); ax[0].set(ylim=(20, 420)); ax[0].set_yticks([20, 50, 100, 200, 400], ['20', '50', '100', '200', '400']); ax[0].minorticks_off()
ax[1].set(ylim=(22.4, 27.3), yticks=(23, 24, 25, 26, 27))
for a, t in zip(ax, ('(a) All trained models (log scale)', '(b) Zoom: mean of our variants', '(c) KARMA (ours), zoom', '(d) Ours w/ CV anchor, zoom', '(e) Ours w/o anchor, zoom')): a.set_title(t, loc='left', pad=5); a.set(xlabel='Training epoch', xlim=(0, 510)); grid(a)
for a, k in zip(ax[2:], ('ou', 'cv', 'none')):   # 별 근처만 확대. 전체 모습은 (b)에 있다
    a.set(xlim=(-14, 305), ylim=(22.2, 24.5), xticks=(0, 100, 200, 300), yticks=(22.5, 23, 23.5, 24, 24.5))
    ep = HIS[k][0, :, 0][HIS[k][..., 1].argmin(1)].astype(int); a.text(.97, .035, 'Selected epochs: ' + ', '.join(map(str, ep)), transform=a.transAxes, ha='right', fontsize=8)
    for (x, y), dx, dy, ha in zip(sorted(zip(ep, HIS[k][..., 1].min(1))), (-7, 0, 7), (-.035, None, -.035), ('right', 'center', 'left')): a.text(x + dx, HIS[k][..., 1].min() - .15 if dy is None else y + dy, f'{y:.2f}', ha=ha, va='center', fontsize=8, zorder=9, bbox={'fc': 'white', 'ec': 'none', 'pad': .6, 'alpha': .85})
for i in (0, 1, 2): ax[i].set_ylabel('Held-out center error (px)')
fig.legend(handles=[Line2D([], [], color=ST[k][1], ls=ST[k][2], lw=LW, label=ST[k][0]) for k in ('ou', 'cv', 'none', 'diffmot')], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5, 1.005), columnspacing=1.8, handlelength=2.6)
fig.legend(handles=[Line2D([], [], color='#555555', lw=.7, alpha=.6, label='Thin: single seed'), Line2D([], [], color='#555555', lw=LW + .15, label='Thick: mean of 3 seeds'), Line2D([], [], ls='none', marker='*', ms=7, mfc='white', mec=INK, mew=.7, label='Selected epoch of each seed (number: selection score, px)')], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, .965), columnspacing=1.5, handlelength=2.2)
fig.tight_layout(rect=(0, 0, 1, .915), w_pad=1.2, h_pad=1.2, pad=.3); save(fig, 'fig3_training_stability')

# ---- Fig. 4: 예측 경로 예시 (시드 0, KARMA 오차 순위 5%, 50%, 95%). 세 칸 모두 가로세로 비율과 축척이 같아 눈에 보이는 거리가 실제 거리다 ----
with open(os.path.join(OUT, 'examples.json')) as f: EX = json.load(f)['examples']
TR = {'ou': (ST['ou'][1], '-'), 'none': (ST['none'][1], ST['none'][2]), 'diffmot': (ST['diffmot'][1], '-'), 'a_ou': (GREY, (0, (4, 1.5)))}
W, H, L, IN = 6.875, 5.45, .5, 4.75 / 250   # 그림 크기(인치), 왼쪽 여백, 1px의 길이(인치)
fig = plt.figure(figsize=(W, H)); top = H - .72
for x, t, x0, (y0, y1) in zip(EX, ('(a) Low error (5th pct.)', '(b) Median error (50th pct.)', '(c) High error (95th pct.): failure case'), (305, 860, 385), ((291, 347), (507, 574), (443, 487))):
    h = (y1 - y0) * IN; a = fig.add_axes([L / W, (top - h) / H, 250 * IN / W, h / H]); mid = top - h / 2; top -= h + .52; T = lambda i, v, r, **w: fig.text((5.42 + i) / W, (mid + .36 - .18 * r) / H, v, va='center', fontsize=8, **w)
    ob, gt = np.array(x['observed']), np.array(x['gt'])
    a.plot(*np.r_[ob[-1:], gt].T, color=INK, lw=.8, marker='.', ms=3.5, zorder=3); a.plot(*gt[-1], marker='*', ms=10, color='#f2b134', mec=INK, mew=.6, zorder=7)
    a.plot(*ob.T, color=INK, lw=1, marker='o', ms=3.4, mfc='white', mew=.8, zorder=6)
    T(0, 'Error (px)', 0); T(.98, '$g=16$', 0, ha='right'); T(1.38, 'mean', 0, ha='right')
    for i, (k, (c, l)) in enumerate(TR.items()):
        q = np.array(x[k]); mk = ST[k][3] if k in ST else 'X'; e = np.linalg.norm(q - gt, axis=1); assert abs(e.mean() - x['err'][k]) < 1e-3
        a.plot(*q.T, color=c, ls=l, lw=LW, zorder=5); a.plot(*q[-1], marker=mk, ms=4.8, color=c, mec='white', mew=.4, zorder=8)
        B = lambda v, f: {'weight': 'bold'} if v <= min(f(np.linalg.norm(np.array(x[j]) - gt, axis=1)) for j in TR) else {}; T(0, {'ou': 'KARMA', 'none': 'w/o anchor', 'diffmot': 'DiffMOT', 'a_ou': 'Kal. + OU'}[k], i + 1); T(.98, f'{e[-1]:.1f}', i + 1, ha='right', **B(e[-1], lambda v: v[-1])); T(1.38, f'{e.mean():.1f}', i + 1, ha='right', **B(e.mean(), np.mean))
    a.set(xlim=(x0, x0 + 250), ylim=(y1, y0), ylabel='$y$ (px)'); a.set_xticks(range(-(-x0 // 50) * 50, x0 + 251, 50)); a.set_yticks(range(-(-y0 // 20) * 20, y1, 20)); a.set_title(t, loc='left', pad=5); grid(a, 'both')
    print('fig4', t, {k: (np.round(x[k][-1], 1).tolist(), round(float(np.linalg.norm(np.array(x[k][-1]) - gt[-1])), 1), round(x['err'][k], 1)) for k in TR}, 'star', gt[-1])
a.set_xlabel('$x$ (px)')
fig.legend(handles=[Line2D([], [], color=INK, lw=1, marker='o', ms=3.4, mfc='white', mew=.8, label='Observed (6 frames)'), Line2D([], [], color=INK, lw=.8, marker='.', ms=3.5, label='Ground truth'), Line2D([], [], ls='none', marker='*', ms=10, color='#f2b134', mec=INK, mew=.6, label='True position at $g=16$')]
    + [Line2D([], [], color=c, ls=l, lw=LW, marker=ST[k][3] if k in ST else 'X', ms=4.8, mec='white', mew=.4, label=ST[k][0] if k in ST else 'Kalman + OU (no learning)') for k, (c, l) in TR.items()], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5, 1.0), columnspacing=1.4, handlelength=2.6)
save(fig, 'fig4_qualitative')

# ---- 표와 캡션 ----
def cell(v, n, best): s = f'{v.mean() + 1e-9:.{n}f}' + (f' {{\\scriptsize$\\pm${v.std(ddof=1):.{n}f}}}' if len(v) > 1 else ''); return f'\\textbf{{{s}}}' if best else s
cols = [(lambda a: a[:, 0].mean(1), 2, min), (lambda a: a[:, 0, 0], 2, min), (lambda a: a[:, 0, 15], 2, min), (lambda a: a[:, 1].mean(1), 3, max)]
order = [('a_none', 'Last position'), ('a_cv', 'Kalman + CV'), ('a_ou', 'Kalman + OU'), None, ('diffmot', 'DiffMOT'), ('none', 'Ours w/o anchor'), ('cv', 'Ours w/ CV anchor'), ('ou', 'KARMA (ours)')]
body = '\n'.join('    \\midrule' if o is None else f'    {o[1]} & ' + ' & '.join(cell(f(VAL[o[0]]), n, f(VAL[o[0]]).mean() == w(f(x).mean() for x in VAL.values())) for f, n, w in cols) + ' \\\\' for o in order)
d = lambda a, b, g=slice(None): 100 * (1 - VAL[a][:, 0, g].mean() / VAL[b][:, 0, g].mean())
fig_ = lambda env, name, cap, lab: f'\\begin{{{env}}}[t]\n  \\centering\n  \\includegraphics[width=\\linewidth]{{{name}.pdf}}\n  \\caption{{{cap}}}\n  \\label{{fig:{lab}}}\n\\end{{{env}}}\n'
TEX = ('% 필요한 패키지: graphicx, booktabs, cleveref (CVPR 양식에 이미 들어 있음)\n\n' + fig_('figure*', 'fig1_occlusion_length',
 f'\\textbf{{Position prediction under increasing occlusion length}} on the SportsMOT validation set (45 clips). (a) Center error and (b) IoU; lines are means over 3 seeds. Gray lines use no learning. (c) Reduction of the mean center error relative to DiffMOT. (d) Center error minus that of KARMA on an enlarged axis; bands are $\\pm$1 standard deviation of the per-seed differences, and DiffMOT leaves the axis at large $g$. KARMA reduces the center error by {d("ou","diffmot"):.1f}\\% on average and by {d("ou","diffmot",15):.1f}\\% at $g=16$, while DiffMOT is slightly better for $g\\le 2$.', 'occlusion') + '\n' + fig_('figure', 'fig2_ablation',
 '\\textbf{Ablation.} Mean center error on the validation set. Markers are individual seeds; bars show the mean and $\\pm$1 standard deviation (3 seeds). (b) enlarges our three variants. Errors are averaged over $g=1$--$16$. The axes do not start at zero. KARMA outperforms the variant without an anchor in all 3 seeds; its difference to the constant-velocity (CV) anchor is not conclusive (2 of 3 seeds).', 'ablation') + '\n' + fig_('figure*', 'fig3_training_stability',
 '\\textbf{Training stability.} Center error on held-out training games, evaluated every 10 epochs. (a) Geometric means over 3 seeds; thin lines are the individual DiffMOT seeds. (b) Means of our variants on an enlarged linear axis. The error rises again with longer training, so we select an epoch on the held-out games. (c--e) Enlarged view around the selected epochs: thin lines are seeds, the thicker line is the mean. Axes in (b--e) do not start at zero and values above them are cut off. Stars mark the epoch selected for each seed (listed for seeds 0, 1, 2); their errors are ' + '; '.join(f"{n}: {', '.join(f'{v:.2f}' for v in HIS[k][..., 1].min(1))}" for k, n in (('ou', 'KARMA'), ('cv', 'CV anchor'), ('none', 'no anchor'), ('diffmot', 'DiffMOT'))) + ' px. These are selection scores, not the validation results in \\cref{tab:results}.', 'training') + '\n' + fig_('figure*', 'fig4_qualitative',
 '\\textbf{Qualitative examples} (seed 0) of 16-frame predictions. To avoid cherry-picking, we take validation windows in which the player moves more than 100 px within 16 frames, keep every 10th window, rank them by the error of KARMA, and show the 5th, 50th, and 95th percentiles. Mean center errors of KARMA / DiffMOT are ' + ', '.join(f"{x['err']['ou']:.1f} / {x['err']['diffmot']:.1f}" for x in EX) + ' px. In (b), DiffMOT and the Kalman + OU anchor alone are closer to the ground truth than KARMA; in (c), the image position changes abruptly after near standstill, through player or camera motion, and all methods miss it. Markers at the line ends are predictions at $g=16$, to be compared with the star. All panels share one scale for $x$ and $y$. Numbers give the center error at $g=16$ and its mean over the 16 frames (best in bold).', 'qualitative') +
 f'\n\\begin{{table}}[t]\n  \\caption{{\\textbf{{Results on the SportsMOT validation set.}} Mean $\\pm$ standard deviation over 3 seeds. Errors are center distances in pixels, averaged over $g=1$--$16$ unless stated. Best mean in bold; KARMA and the CV anchor are not conclusively different.}}\n  \\label{{tab:results}}\n  \\centering\n  \\resizebox{{\\linewidth}}{{!}}{{%\n  \\begin{{tabular}}{{@{{}}lcccc@{{}}}}\n    \\toprule\n    Method & Error $\\downarrow$ & $g{{=}}1$ $\\downarrow$ & $g{{=}}16$ $\\downarrow$ & IoU $\\uparrow$ \\\\\n    \\midrule\n{body}\n    \\bottomrule\n  \\end{{tabular}}}}\n\\end{{table}}\n')
with open(os.path.join(OUT, 'figures_and_table.tex'), 'w', encoding='utf-8') as f: f.write(TEX)
for k, v in VAL.items(): print(k, [f'{x:.3f}' for x in (v[:, 0].mean(), v[:, 0, 0].mean(), v[:, 0, 15].mean(), v[:, 1].mean())], v[:, 0].mean(1).std(ddof=1).round(3) if len(v) > 1 else '')
print('gain', d('ou', 'diffmot'), d('ou', 'diffmot', 15), 'best epochs', {k: HIS[k][0, :, 0][HIS[k][..., 1].argmin(1)].astype(int).tolist() for k in HIS})
