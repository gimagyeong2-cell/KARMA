"""KARMA 최종 실험. 네 모델을 같은 데이터, 같은 epoch, 같은 채점으로 비교한다.
  ou      : ① KARMA   앵커 = 칼만 + OU
  none    : ③ 앵커 제거 마지막으로 본 위치에서 시작
  diffmot : 원본 DiffMOT (다음 1프레임 예측을 이어 붙여 16프레임까지)
  cv      : ② OU 제거  앵커 = 칼만 + 등속
식: x̂(g) = A(g) + σ(g)·f(최근 6프레임, g, d),  d = (앵커 중심 - 마지막으로 본 중심) / σ(g)
①②③은 완전히 같은 코드이고 앵커만 다르다 (③은 d = 0).
사용법: python karma_final.py --quick  (전체 과정을 조금만 돌려 오류 확인)
        python karma_final.py          (본 학습. 끊기면 같은 명령으로 이어서 한다)
데이터 쓰임: train 40개 = 학습용 + 선택용(같은 경기는 한쪽에만), val 45개 = 마지막 채점에만 사용
우리가 쓴 코드: 이 파일 / 원본 코드: DiffMOT 폴더 (수정하지 않음)"""
import csv, json, math, os, sys, time, zipfile
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit

QUICK = '--quick' in sys.argv
WORK = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WORK, 'results_final' + ('_test' if QUICK else ''))
sys.path.insert(0, os.path.join(WORK, 'DiffMOT'))
from models.autoencoder import D2MP                                  # DiffMOT 원본
from models.condition_embedding import History_motion_embedding      # DiffMOT 원본
from models.diffusion import HMINet                                  # DiffMOT 원본

assert torch.cuda.is_available(), 'GPU가 없어요'
G, HIST, BS, LR = 16, 5, 2048, 1e-4                     # BS, LR: 원본 DiffMOT 설정
LAM, ALPHA = 1.43164086, 2.0                            # 1차 탐색에서 선택용 영상으로 고른 값
EPOCHS, EVERY = (2, 1) if QUICK else (500, 10)
SEEDS = (0, 1) if QUICK else (0, 1, 2)
MODELS = ('ou', 'none', 'diffmot', 'cv')                # 돌리는 순서
WH = np.array([1280., 720.]); WH4 = np.r_[WH, WH]
LABEL = {'diffmot': 'DiffMOT (원본)', 'ou': '① KARMA (칼만+OU)', 'cv': '② 칼만+등속', 'none': '③ 앵커 없음'}
BASE = {'none': '마지막 위치 (학습 없음)', 'cv': '칼만+등속 (학습 없음)', 'ou': '칼만+OU (학습 없음)'}
os.makedirs(OUT, exist_ok=True)
dev = 'cuda'
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)


def save(obj, path):
    """저장 도중에 끊겨도 파일이 깨지지 않게 임시 파일에 쓴 뒤 이름을 바꾼다."""
    torch.save(obj, path + '.tmp'); os.replace(path + '.tmp', path)


# ---------- 데이터 ----------
class KF:
    """ByteTrack 칼만 (xyah, 등속), 노이즈 설정 원본 그대로."""
    sp, sv = 1 / 20, 1 / 160
    F = np.eye(8); F[:4, 4:] = np.eye(4); Hm = np.eye(4, 8)

    def __init__(self, z):
        h = z[3]; self.x = np.r_[z, np.zeros(4)]
        self.P = np.diag(np.square([2*self.sp*h, 2*self.sp*h, 1e-2, 2*self.sp*h, 10*self.sv*h, 10*self.sv*h, 1e-5, 10*self.sv*h]))

    def step(self, z):
        h = self.x[3]
        Q = np.diag(np.square([self.sp*h, self.sp*h, 1e-2, self.sp*h, self.sv*h, self.sv*h, 1e-5, self.sv*h]))
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + Q
        h = self.x[3]; R = np.diag(np.square([self.sp*h, self.sp*h, 1e-1, self.sp*h]))
        S = self.Hm @ self.P @ self.Hm.T + R; K = np.linalg.solve(S, self.Hm @ self.P).T
        self.x = self.x + K @ (z - self.Hm @ self.x); self.P = self.P - K @ S @ K.T


def prepare(split, exclude=()):
    """시점마다: lag(최근 6박스, lag[:,k]=k프레임 전), pos·vel(칼만 추정), fut(1~16프레임 뒤 정답), valid."""
    out = {k: [] for k in ['lag', 'pos', 'vel', 'fut', 'valid', 'vid']}
    root = os.path.join(WORK, 'karma_data', 'gt', split)
    for seq in sorted(os.listdir(root)):
        if any(e in seq for e in exclude): continue
        gt = np.loadtxt(os.path.join(root, seq, 'gt', 'gt.txt'), delimiter=',')
        for tid in np.unique(gt[:, 1]):
            t = gt[gt[:, 1] == tid]; t = t[np.argsort(t[:, 0])]
            box = np.c_[t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2, t[:, 4], t[:, 5]]
            for b in np.split(box, np.where(np.diff(t[:, 0]) != 1)[0] + 1):   # 끊긴 곳에서 나누기
                n = len(b)
                if n < HIST + 2: continue
                z = np.c_[b[:, :2], b[:, 2] / b[:, 3], b[:, 3]]
                kf = KF(z[0]); kx = [kf.x.copy()]
                for i in range(1, n): kf.step(z[i]); kx.append(kf.x.copy())
                kx = np.array(kx); idx = np.arange(HIST, n - 1); fi = idx[:, None] + np.arange(1, G + 1)[None]
                out['lag'].append(np.stack([b[idx - k] for k in range(HIST + 1)], 1))
                out['pos'].append(kx[idx, :2]); out['vel'].append(kx[idx, 4:6])
                out['fut'].append(b[np.minimum(fi, n - 1)]); out['valid'].append(fi < n)
                out['vid'].append(np.full(len(idx), seq.rsplit('_c', 1)[0]))   # 원본 경기 이름
    return {k: np.concatenate(v) for k, v in out.items()}


def load(split):
    f = os.path.join(WORK, f'cache2_{split}.npz')
    if not os.path.exists(f):
        print(f'{split} 데이터 준비 중 (처음 한 번만)...', flush=True)
        np.savez(f, **prepare(split, ['HdiyOtliFiw'] if split == 'train' else []))
    return dict(np.load(f))


def take(d, i): return {k: v[i] for k, v in d.items()}


def learn_hold():
    """train 40개를 학습용과 선택용으로 나눈다. 경기 5개 중 1개꼴로 선택용, 같은 경기는 한쪽에만."""
    d = load('train'); games = np.unique(d['vid']); h = np.isin(d['vid'], games[::5])
    print(f"경기 {len(games)}개 중 선택용 {len(games[::5])}개 | 시점: 학습용 {(~h).sum()}, 선택용 {h.sum()}", flush=True)
    learn, hold = take(d, ~h), take(d, h)
    if QUICK: learn = take(learn, slice(None, None, 10))
    return learn, take(hold, slice(None, None, 40 if QUICK else 4))    # 이웃 시점은 거의 같아서 띄엄띄엄 채점


# ---------- 앵커와 채점 ----------
def phi_ou(B, A, tau): return B + np.r_[0, np.cumsum(A * np.exp(-np.arange(1, G) / tau))]


def fit_ou(d):
    """train에서 g별 최소제곱 Φ를 구하고 OU 곡선(b, a, τ)을 맞춘다."""
    v, ls = d['vel'], []
    for j in range(G):
        m = d['valid'][:, j]; dd = d['fut'][m, j, :2] - d['pos'][m]
        ls.append((dd * v[m]).sum() / (v[m] ** 2).sum())
    p, _ = curve_fit(lambda x, B, A, tau: phi_ou(B, A, tau)[x.astype(int) - 1], np.arange(1, G + 1), ls,
                     p0=[1, .7, 20], bounds=([0, 0, .5], [2, 2, 1e4]))
    return [float(x) for x in p]


def anchors(d, kind, ou):
    """(N, 16, 4) px. 중심만 움직이고 너비·높이는 마지막으로 본 값."""
    p = np.repeat(d['lag'][:, :1], G, 1).copy()
    if kind != 'none':
        phi = phi_ou(*ou) if kind == 'ou' else np.arange(1, G + 1.)
        p[..., :2] = d['pos'][:, None] + phi[None, :, None] * d['vel'][:, None]
    return p


def score(pred, d):
    """g별 (중심 오차 px, IoU)."""
    t, m = d['fut'], d['valid']; wh = np.clip(pred[..., 2:], 1e-3, None)
    err = np.linalg.norm(pred[..., :2] - t[..., :2], axis=-1)
    lo = np.maximum(pred[..., :2] - wh / 2, t[..., :2] - t[..., 2:] / 2)
    hi = np.minimum(pred[..., :2] + wh / 2, t[..., :2] + t[..., 2:] / 2)
    inter = np.prod(np.clip(hi - lo, 0, None), -1)
    iou = inter / (np.prod(wh, -1) + np.prod(t[..., 2:], -1) - inter)
    return np.array([[x[:, j][m[:, j]].mean() for j in range(G)] for x in (err, iou)])


def conditions(d):
    """DiffMOT 원본과 같은 입력 (N, 5, 8): 최근 5박스와 그 변화량. 0~1 좌표."""
    b = d['lag'][:, ::-1] / WH4
    return np.concatenate([b[:, 1:], np.diff(b, axis=1)], 2)


# ---------- 모델 ----------
class GEmbed(nn.Module):
    """g(1~16) → 사인 임베딩 → MLP → 256. 마지막 층을 0으로 시작해서 처음엔 원본 DiffMOT와 같은 context."""
    def __init__(self, d=256):
        super().__init__()
        self.d = d
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, g):
        half = self.d // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=g.device) / half)
        ang = g.float()[:, None] * freqs[None]
        return self.mlp(torch.cat([ang.sin(), ang.cos()], -1))


def giou_cxcywh(a, b, eps=1e-7):
    """박스 [cx, cy, w, h]의 GIoU. 크기가 음수로 예측돼도 터지지 않게 w, h를 아주 작은 양수로 자른다."""
    aw, ah = a[:, 2].clamp(min=1e-6), a[:, 3].clamp(min=1e-6)
    bw, bh = b[:, 2].clamp(min=1e-6), b[:, 3].clamp(min=1e-6)
    ax1, ay1, ax2, ay2 = a[:, 0] - aw / 2, a[:, 1] - ah / 2, a[:, 0] + aw / 2, a[:, 1] + ah / 2
    bx1, by1, bx2, by2 = b[:, 0] - bw / 2, b[:, 1] - bh / 2, b[:, 0] + bw / 2, b[:, 1] + bh / 2
    inter = (torch.min(ax2, bx2) - torch.max(ax1, bx1)).clamp(min=0) * (torch.min(ay2, by2) - torch.max(ay1, by1)).clamp(min=0)
    union = aw * ah + bw * bh - inter
    iou = inter / (union + eps)
    hull = (torch.max(ax2, bx2) - torch.min(ax1, bx1)) * (torch.max(ay2, by2) - torch.min(ay1, by1))
    return iou - (hull - union) / (hull + eps)


class KARMA(nn.Module):
    def __init__(self, sig_scale, lam=0.0, alpha=1.0, eps=1e-3, d=256):
        """sig_scale: (G, 4) 정규화 좌표에서 g프레임 이동 크기 σ(g). 잔차를 σ(g)로 나눠 크기 1 근처에서 학습
        (잔차는 0.01 수준이라 그대로 두면 확산 노이즈(크기 1)에 묻힘). g별로 공평하게 만드는 ÷σ(g)와 같은 역할.
        lam: GIoU 항 비중 λ, alpha: 긴 g 가중치 w(g) = 1 + α·(g-1)/15."""
        super().__init__()
        self.encoder = History_motion_embedding()                              # 원본과 같은 인코더
        self.gemb = GEmbed(d)                                                  # 새로 추가
        self.net = HMINet(point_dim=4, context_dim=d, tf_layer=3, residual=False)  # 원본 sportsmot.yaml 설정
        # 마지막 출력층을 0으로 시작 → 처음 예측 = 앵커 그대로 (무작위 초기값이면 정규화 좌표 ±1, 약 1,000px 벗어남)
        last = self.net.linear
        # d(g) = (앵커 중심 - 마지막으로 본 중심) / σ(g). 0으로 시작해서 처음엔 영향이 없다
        self.demb = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.demb[-1].weight); nn.init.zeros_(self.demb[-1].bias)
        nn.init.zeros_(last._layer.weight); nn.init.zeros_(last._layer.bias); nn.init.zeros_(last._hyper_bias.weight)
        self.register_buffer('sig', torch.as_tensor(sig_scale, dtype=torch.float32))
        self.lam, self.alpha, self.eps = lam, alpha, eps

    def context(self, cond, g, anchor):
        off = (anchor[:, :2] - cond[:, -1, :2]) / self.sig[g.long() - 1][:, :2]
        return self.encoder(cond).view(cond.shape[0], -1) + self.gemb(g) + self.demb(off)

    def forward(self, batch):
        """원본 D2MP_OB.forward와 같은 확산 로스에서 정답만 r*/σ(g)로 바꾸고, GIoU를 더한다."""
        g = batch['g']; s = self.sig[g.long() - 1]
        x0 = batch['residual'] / s
        ctx = self.context(batch['condition'], g, batch['anchor'])
        t = torch.rand(x0.shape[0], device=x0.device) * (1. - self.eps) + self.eps
        noise = torch.randn_like(x0); C = -x0; tt = t[:, None]
        x_noisy = x0 + C * tt + tt.sqrt() * noise
        C_pred = self.net(x_noisy, beta=t.log() / 4, context=ctx)
        noise_pred = (x_noisy - (tt - 1) * C_pred) / tt.sqrt()
        w1, w2 = (tt ** 2 - tt + 1) / tt, (tt ** 2 - tt + 1) / (1 - tt + self.eps)   # 원본 가중치 그대로
        per = (w1 * F.smooth_l1_loss(C_pred, C, reduction='none') + w2 * F.smooth_l1_loss(noise_pred, noise, reduction='none')).mean(1)
        d2mp = per.mean()
        x_hat = batch['anchor'] - C_pred * s                   # x0 예측 = -C_pred → x̂ = A(g) + σ(g)·x0
        wg = 1 + self.alpha * (g - 1) / 15
        giou = (wg * (1 - giou_cxcywh(x_hat, batch['target']))).mean()
        return {'loss': d2mp + self.lam * giou, 'd2mp': d2mp.detach(), 'giou': giou.detach()}

    @torch.no_grad()
    def predict(self, cond, g, anchor):
        """원본 sample()의 1스텝, 시작점 0 (결정적): x0 = -C_pred. 원본은 [-1,1]로 자르지만 여기선 σ 단위라 ±5."""
        ctx = self.context(cond, g, anchor)
        zeros = torch.zeros_like(anchor)
        C_pred = self.net(zeros, beta=torch.zeros(anchor.shape[0], device=anchor.device), context=ctx)
        return anchor + (-C_pred).clamp(-5., 5.) * self.sig[g.long() - 1]


def build(kind, cfg, seed):
    torch.manual_seed(seed)
    if kind == 'diffmot':     # 원본 sportsmot.yaml 설정
        c = SimpleNamespace(diffnet='HMINet', encoder_dim=256, tf_layer=3, eps=1e-3)
        return D2MP(c, encoder=History_motion_embedding()).to(dev)
    return KARMA(np.array(cfg['SIG']), lam=LAM, alpha=ALPHA).to(dev)


@torch.no_grad()
def rollout(step, cond):
    """1프레임 예측을 16번 이어 붙이기. step: (B,5,8) → 다음 프레임까지의 변화량 (B,4)."""
    out = []
    for _ in range(G):
        delta = step(cond); box = cond[:, -1, :4] + delta
        cond = torch.cat([cond[:, 1:], torch.cat([box, delta], 1)[:, None]], 1); out.append(box)
    return torch.stack(out, 1)


@torch.no_grad()
def predict(model, kind, d, ou, bs=8192):
    model.eval(); cond = conditions(d); out = np.empty((len(cond), G, 4))
    anc = None if kind == 'diffmot' else anchors(d, kind, ou) / WH4
    for i in range(0, len(cond), bs):
        c = T(cond[i:i + bs])
        if kind == 'diffmot':
            p = rollout(lambda x: model.diffusion.sample(model.encoder(x), 1, False)[0], c)
        else:
            p = torch.stack([model.predict(c, torch.full((len(c),), j + 1., device=dev), T(anc[i:i + bs, j])) for j in range(G)], 1)
        out[i:i + bs] = p.cpu().numpy()
    return out * WH4


def train_tensors(d, kind, ou):
    """학습 데이터를 통째로 GPU에 올린다 (작아서 가능, DataLoader보다 빠름)."""
    x = {'cond': T(conditions(d)), 'fut': T(d['fut'] / WH4), 'last': T(d['lag'][:, 0] / WH4),
         'gmax': torch.as_tensor(d['valid'].sum(1), device=dev)}
    if kind != 'diffmot': x['anc'] = T(anchors(d, kind, ou) / WH4)
    return x


def loss_of(model, kind, x, i):
    if kind == 'diffmot':     # 원본 학습: 바로 다음 프레임까지의 변화량
        return {'loss': model({'condition': x['cond'][i], 'delta_bbox': x['fut'][i, 0] - x['last'][i]})}
    g = (torch.rand(len(i), device=dev) * x['gmax'][i]).long() + 1       # 1 ~ min(16, 남은 프레임)
    tgt, anc = x['fut'][i, g - 1], x['anc'][i, g - 1]
    return model({'condition': x['cond'][i], 'g': g.float(), 'anchor': anc, 'target': tgt, 'residual': tgt - anc})


def fit(kind, cfg, learn, hold, od, epochs, seed):
    """학습하면서 EVERY epoch마다 선택용 영상으로 채점. 중간에 멈추지 않고 epochs까지 학습한다.
    가장 좋았던 모델은 best.pt, 이어 하기용은 last.pt. 반환: 채점 기록 [epoch, 중심오차px, IoU]."""
    os.makedirs(od, exist_ok=True); ck = os.path.join(od, 'last.pt')
    model = build(kind, cfg, seed); opt = torch.optim.Adam(model.parameters(), lr=LR); hist, start = [], 1
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev); model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); hist, start = s['hist'], s['epoch'] + 1
        print('이어서 학습: epoch', start, flush=True)
    if start > epochs: return hist                                        # 이미 끝난 학습
    x = train_tensors(learn, kind, cfg['OU']); n = len(x['cond']) // BS
    for ep in range(start, epochs + 1):
        torch.manual_seed(seed * 100000 + ep)                            # 끊겼다 이어 해도 같은 순서
        model.train(); t0 = time.time(); acc = torch.zeros((), device=dev); perm = torch.randperm(len(x['cond']), device=dev)
        for k in range(n):
            loss = loss_of(model, kind, x, perm[k * BS:(k + 1) * BS])['loss']
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); acc += loss.detach()
        avg, sec = acc.item() / n, time.time() - t0
        assert np.isfinite(avg), f'{kind} epoch {ep}: 로스가 숫자가 아니에요'
        msg = f'  epoch {ep:4d}/{epochs}  loss {avg:.4f}  {sec:.1f}초'
        if ep % EVERY == 0 or ep == epochs:
            e, i = score(predict(model, kind, hold, cfg['OU']), hold); hist.append([ep, float(e.mean()), float(i.mean())])
            if hist[-1][1] <= min(h[1] for h in hist): save({'model': model.state_dict(), 'epoch': ep}, os.path.join(od, 'best.pt'))
            save({'model': model.state_dict(), 'opt': opt.state_dict(), 'epoch': ep, 'hist': hist}, ck)
            with open(os.path.join(od, 'history.csv'), 'w', newline='') as f: csv.writer(f).writerows([['epoch', 'px', 'iou'], *hist])
            msg += f'  | 선택용 {e.mean():.2f}px, IoU {i.mean():.3f}'
        print(msg, flush=True)
    del x, model, opt; torch.cuda.empty_cache()
    return hist


# ---------- 점검: 하나라도 틀리면 학습을 시작하지 않는다 ----------
def check():
    tr, va = load('train'), load('val')
    def near(name, got, want, tol):
        print(f"  {'✔' if abs(got - want) <= tol else '✘'} {name}: {got:.3f} (기준 {want:.3f})", flush=True)
        assert abs(got - want) <= tol, f'{name} 값이 기준과 달라요'
    print('\n[점검 1] 데이터와 앵커', flush=True)
    near('train 시점 수', len(tr['lag']), 254974, 0); near('val 시점 수', len(va['lag']), 289285, 0)
    ou = fit_ou(tr)
    for n, got, want, tol in zip(['b', 'a', 'τ'], ou, [0.900, 0.996, 18.61], [.002, .002, .05]): near('OU ' + n, got, want, tol)
    for k, want in (('none', 41.33), ('cv', 30.24), ('ou', 28.80)): near('val ' + BASE[k], score(anchors(va, k, ou), va)[0].mean(), want, .02)
    d2 = ((tr['fut'][..., :2] - tr['lag'][:, :1, :2]) ** 2).sum(-1)      # σ(g): g프레임 동안 움직인 거리의 RMS
    sig = np.sqrt([d2[:, j][tr['valid'][:, j]].mean() for j in range(G)])
    near('σ(1) px', sig[0], 8.446, .01); near('σ(16) px', sig[15], 97.607, .01)
    cfg = {'OU': [float(v) for v in ou], 'SIG': (sig[:, None] / WH4[None]).tolist()}

    print('\n[점검 2] 학습 전 예측 = 앵커, 앵커 입력이 실제로 학습되는가', flush=True)
    vs = take(va, slice(None, None, 100)); tr = take(tr, slice(None, None, 20))
    for k in ('ou', 'cv', 'none'):
        m = build(k, cfg, 0); near(LABEL[k] + ' 학습 전 차이 px', np.abs(predict(m, k, vs, ou) - anchors(vs, k, ou)).max(), 0, .05)
        x = train_tensors(tr, k, ou); opt = torch.optim.Adam(m.parameters(), lr=LR); m.train()
        for _ in range(10):
            loss = loss_of(m, k, x, torch.randint(len(x['cond']), (BS,), device=dev))['loss']
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        moved = m.demb[-1].bias.abs().sum().item()
        print(f"  {'✔' if moved > 0 else '✘'} {LABEL[k]} 10번 학습: 로스 {loss.item():.3f}, 앵커 입력층 변화 {moved:.4f}", flush=True)
        assert np.isfinite(loss.item()) and moved > 0

    print('\n[점검 3] 원본 DiffMOT의 이어 붙이기', flush=True)
    c = T(conditions(va))
    run = lambda f: score(np.concatenate([rollout(f, c[i:i + 65536]).cpu().numpy() for i in range(0, len(c), 65536)]) * WH4, va)[0]
    near('"움직이지 않음" 평균 px', run(lambda x: torch.zeros_like(x[:, -1, 4:])).mean(), 41.33, .02)
    near('"직전 속도 유지" g=16 px', run(lambda x: x[:, -1, 4:])[-1], 58.7, .06)
    json.dump({**cfg, 'LAM': LAM, 'ALPHA': ALPHA, 'LR': LR, 'EPOCHS': EPOCHS}, open(os.path.join(OUT, 'cfg.json'), 'w'), indent=1)
    print('점검 모두 통과 ✔', flush=True)
    return cfg


# ---------- 채점 ----------
def run_dir(kind, seed): return os.path.join(OUT, f'seed{seed}', kind)


def val_predict(kind, seed, cfg, d):
    s = torch.load(os.path.join(run_dir(kind, seed), 'best.pt'), map_location=dev)
    m = build(kind, cfg, seed); m.load_state_dict(s['model']); torch.manual_seed(0)
    return predict(m, kind, d, cfg['OU']), s['epoch']


def report(cfg, va, seeds):
    """seeds까지 끝난 결과로 표, 그래프, zip을 만든다. 시드가 하나 끝날 때마다 부른다."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    for f in fm.findSystemFonts():
        if 'NanumGothic' in f: fm.fontManager.addfont(f)
    plt.rcParams['font.family'] = ['NanumGothic', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
    R, ep = {}, {}                                                       # R[방법] = (시드 수, 2, 16): 중심 오차 px, IoU
    for k in ('none', 'cv', 'ou'): R[BASE[k]] = score(anchors(va, k, cfg['OU']), va)[None]
    for k in ('diffmot', 'ou', 'cv', 'none'):
        rs = []
        for s in seeds:
            f = os.path.join(run_dir(k, s), 'val.json')                  # 한 번 채점한 것은 다시 계산하지 않음
            if not os.path.exists(f):
                p, e = val_predict(k, s, cfg, va); json.dump({'epoch': e, 'score': score(p, va).tolist()}, open(f, 'w'))
            v = json.load(open(f)); rs.append(v['score']); ep[k, s] = v['epoch']
        R[LABEL[k]] = np.array(rs)

    pm = lambda x, n: f'{x.mean():.{n}f}' + (f' ± {x.std(ddof=1):.{n}f}' if len(x) > 1 else '')
    print(f'\n### 결과: val 45개 영상, 시드 {list(seeds)} (평균 ± 표준편차)\n평균 px | g=1 px | g=16 px | IoU | 방법 | 시드별 평균 px', flush=True)
    rows = [['방법', '시드', '고른 epoch', '지표', '평균'] + [f'g={j}' for j in range(1, G + 1)]]
    for name, r in R.items():
        e, i = r[:, 0], r[:, 1]; kind = next((k for k in LABEL if LABEL[k] == name), None)
        print('###', ' | '.join([pm(e.mean(1), 2), pm(e[:, 0], 2), pm(e[:, 15], 2), pm(i.mean(1), 3), name, ', '.join(f'{v:.2f}' for v in e.mean(1))]), flush=True)
        for q in range(len(r)):
            for w, x, n in (('중심오차px', e[q], 3), ('IoU', i[q], 4)):
                rows.append([name, seeds[q] if kind else '-', ep[kind, seeds[q]] if kind else '-', w, round(float(x.mean()), n), *np.round(x, n).tolist()])
    with open(os.path.join(OUT, 'results.csv'), 'w', newline='', encoding='utf-8-sig') as f: csv.writer(f).writerows(rows)
    me = R[LABEL['ou']][:, 0].mean(1)
    for name, r in R.items():
        if name == LABEL['ou']: continue
        win = int((me < r[:, 0].mean(1)).sum())                          # 학습 없는 방법은 값 하나와 비교
        word = '① KARMA가 더 좋음' if win == len(me) else '① KARMA가 더 나쁨' if win == 0 else '차이가 확실하지 않음'
        print(f'### ① 대 {name}: 시드 {len(me)}번 중 {win}번 이김 → {word}', flush=True)

    gs = np.arange(1, G + 1); fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for name, r in R.items():
        st = dict(ls='--', alpha=.7) if '학습 없음' in name else dict(marker='o', ms=4, lw=3 if '①' in name else 1.8)
        for q in (0, 1):
            ln, = ax[q].plot(gs, r[:, q].mean(0), label=name, **st)
            if len(r) > 1: ax[q].fill_between(gs, r[:, q].min(0), r[:, q].max(0), color=ln.get_color(), alpha=.15)
    ax[0].set(title='중심 오차 (낮을수록 좋음)', xlabel='안 보인 프레임 수 g', ylabel='px'); ax[1].set(title='IoU (높을수록 좋음)', xlabel='안 보인 프레임 수 g')
    for q in ax: q.grid(alpha=.3); q.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'results.png'), dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for n, k in enumerate(MODELS):
        for s in seeds:
            c = np.loadtxt(os.path.join(run_dir(k, s), 'history.csv'), delimiter=',', skiprows=1, ndmin=2); b = c[:, 1].argmin()
            ax.plot(c[:, 0], c[:, 1], color=f'C{n}', alpha=.8, lw=1.2, label=LABEL[k] if s == seeds[0] else None); ax.plot(c[b, 0], c[b, 1], 'k*', ms=8)
    ax.set(title='선택용 영상의 중심 오차 (별: 고른 epoch)', xlabel='epoch', ylabel='px', yscale='log'); ax.grid(alpha=.3); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'curves.png'), dpi=180); plt.close(fig)

    # 예시: 골라 보여 주지 않도록 ①의 오차 순위로 정한다 (16프레임 동안 100px 넘게 움직인 시점 중 5%, 50%, 95% 위치)
    far = np.linalg.norm(va['fut'][:, 15, :2] - va['lag'][:, 0, :2], axis=1) > 100
    d = take(va, np.where(va['valid'][:, 15] & far)[0][::10]); P = {LABEL[k]: val_predict(k, seeds[0], cfg, d)[0] for k in ('ou', 'none', 'diffmot')}
    P[BASE['ou']] = anchors(d, 'ou', cfg['OU'])
    order = np.argsort(np.linalg.norm(P[LABEL['ou']][..., :2] - d['fut'][..., :2], axis=-1).mean(1))
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for q, (w, t) in zip(ax, ((.05, '잘 맞힌 예 (상위 5%)'), (.5, '보통 (50%)'), (.95, '실패한 예 (하위 5%)'))):
        i = order[int(w * (len(order) - 1))]; h = d['lag'][i, ::-1]
        q.plot(h[:, 0], h[:, 1], 'ko-', ms=4, label='보인 6프레임'); q.plot(d['fut'][i, :, 0], d['fut'][i, :, 1], 'g.-', label='정답')
        for name, p in P.items(): q.plot(p[i, :, 0], p[i, :, 1], '--' if '학습 없음' in name else '-', label=name)
        q.set(title=t, xlabel='x (px)', ylabel='y (px)'); q.axis('equal'); q.invert_yaxis(); q.grid(alpha=.3)
    ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, 'examples.png'), dpi=180); plt.close(fig)


def pack(name, want):
    path = os.path.join(WORK, f'KARMA_{os.path.basename(OUT)}{name}.zip')
    with zipfile.ZipFile(path + '.tmp', 'w', zipfile.ZIP_DEFLATED) as z:
        for r, _, fs in os.walk(OUT):
            for f in fs:
                if want(f): z.write(os.path.join(r, f), os.path.relpath(os.path.join(r, f), WORK))
        z.write(os.path.abspath(__file__), 'karma_final.py')
    os.replace(path + '.tmp', path); print('저장:', path, flush=True)


if __name__ == '__main__':
    cfg = check(); learn, hold = learn_hold(); va = load('val')
    if QUICK:
        va = take(va, slice(None, None, 20))
        fit('ou', cfg, learn, hold, run_dir('ou', 0), 1, 0)              # 1 epoch에서 끊고 아래에서 이어 하기를 시험
    for n, seed in enumerate(SEEDS, 1):
        for kind in MODELS:
            print(f'\n=== 시드 {seed} | {LABEL[kind]} ===', flush=True)
            hist = fit(kind, cfg, learn, hold, run_dir(kind, seed), EPOCHS, seed)
            assert len(hist) == EPOCHS // EVERY, '채점 기록 수가 맞지 않아요'
            b = min(hist, key=lambda r: r[1]); print(f'### 시드 {seed} {LABEL[kind]} 끝: 가장 좋은 epoch {b[0]}, 선택용 {b[1]:.2f}px, IoU {b[2]:.3f}', flush=True)
        report(cfg, va, SEEDS[:n]); pack('', lambda f: not f.endswith(('.pt', '.tmp')))
    pack('_models', lambda f: f == 'best.pt')
    print('### 시험 통과 ✔ 본 학습을 시작해도 돼요' if QUICK else '### 전부 끝 ✔', flush=True)
