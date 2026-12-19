"""Standalone evaluation on SportsMOT val annotations. Never trains or reads cached scores."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
G, HIST = 16, 5

# NumPy-only reference routines from karma_final.py, kept separate so CPU
# baselines do not import the CUDA-only training module.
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


def prepare(root, sequence):
    """시점마다: lag(최근 6박스, lag[:,k]=k프레임 전), pos·vel(칼만 추정), fut(1~16프레임 뒤 정답), valid."""
    out = {k: [] for k in ['lag', 'pos', 'vel', 'fut', 'valid', 'vid']}
    for seq in sorted(os.listdir(root)):
        if (sequence and seq != sequence) or not (root / seq).is_dir(): continue
        gt = np.loadtxt(os.path.join(root, seq, 'gt', 'gt.txt'), delimiter=',')
        gt = np.atleast_2d(gt)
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
    if not out['lag']: raise ValueError('No usable tracks. Check the val path and sequence name.')
    return {k: np.concatenate(v) for k, v in out.items()}


def phi_ou(B, A, tau): return B + np.r_[0, np.cumsum(A * np.exp(-np.arange(1, G) / tau))]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-root', type=Path, default=ROOT/'karma_data/gt/val')
    parser.add_argument('--sequence', help='One validation directory name (default: all)')
    parser.add_argument('--model', choices=['ou','cv','none','diffmot'], default='ou')
    parser.add_argument('--seed', type=int, choices=range(3), default=0)
    parser.add_argument('--config', type=Path, default=ROOT/'results_final/cfg.json')
    parser.add_argument('--batch-size', type=int, default=8192)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--checkpoint', type=Path, help='Trusted best.pt for the chosen model')
    mode.add_argument('--anchor-only', action='store_true', help='Untrained baseline on CPU')
    args = parser.parse_args()
    if args.batch_size < 1 or not args.val_root.is_dir():
        parser.error('Provide a positive batch size and an existing --val-root')
    if args.anchor_only and args.model == 'diffmot':
        parser.error('DiffMOT requires a checkpoint')
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error('Checkpoint file not found')
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    data = prepare(args.val_root, args.sequence)
    if not data['valid'].any(axis=0).all():
        parser.error('At least one continuous 22-frame track is needed for all 16 horizons')
    if args.anchor_only:
        pred = anchors(data, args.model, cfg['OU'])
    else:
        import torch
        if not torch.cuda.is_available():
            parser.error('Checkpoint evaluation requires CUDA')
        import karma_final as training
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model = training.build(args.model, cfg, args.seed)
        model.load_state_dict(state['model'], strict=True)
        torch.manual_seed(0)
        pred = training.predict(model, args.model, data, cfg['OU'], bs=args.batch_size)
        print('Checkpoint epoch:', state['epoch'])
    px, iou = score(pred, data)
    if not np.isfinite([px, iou]).all():
        raise ValueError('Nonfinite metrics')
    print('Samples:', len(pred))
    for g, (e, overlap) in enumerate(zip(px, iou), 1):
        print(f'g={g:2d}  error={e:.3f}px  IoU={overlap:.4f}')
    print(f'Mean error={px.mean():.3f}px  mean IoU={iou.mean():.4f}')


if __name__ == '__main__':
    main()
