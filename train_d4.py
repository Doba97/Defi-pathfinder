"""Approche A : élagage de la composante candidate.  Usage : python train.py [EPOCHS]"""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage
from pathfinder_data import load_train, load_test, dice_score, save_submission

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
BS = 16
SAVE = Path("../bucket") if Path("../bucket").exists() else Path(".")
device = "cuda"
torch.backends.cudnn.benchmark = True


def log(*a):
    print(*a, flush=True)


# ---------- données et découpage (identique au starter) ----------
X, Y = load_train()
X_test = load_test()
perm = np.random.default_rng(0).permutation(len(X))
idx_val, idx_tr = perm[:500], perm[500:]


# ---------- composantes candidates ----------
def disc_center(img):
    return np.unravel_index(ndimage.distance_transform_edt(img > 127).argmax(), img.shape)


def candidate(img, c, dil=4):
    s = img > 127
    lab, _ = ndimage.label(ndimage.maximum_filter(s, size=2 * dil + 1))
    return (s & (lab == lab[c])).astype(np.uint8)


def keep_disc(p, c, dil):
    lab, _ = ndimage.label(ndimage.maximum_filter(p, size=2 * dil + 1))
    k = lab[c]
    return p & (lab == k) if k else p


def prepare(images):
    centers = np.array([disc_center(im) for im in images])
    cands = np.stack([candidate(im, tuple(c)) for im, c in zip(images, centers)])
    return centers, cands


t = time.time()
C_ctr, C = prepare(X)
T_ctr, T = prepare(X_test)
base = dice_score(C[idx_val], Y[idx_val])
log(f"préparation : {time.time() - t:.0f} s | Dice val de la candidate seule : {base:.4f}")

# ---------- tenseurs GPU ----------
Xg, Yg, Cg = (torch.from_numpy(a).to(device) for a in (X, Y, C))
Pg = torch.from_numpy(C_ctr).to(device)
yy, xx = torch.meshgrid(torch.arange(512, device=device), torch.arange(512, device=device), indexing="ij")


def make_input(b, Xs, Cs, Ps):
    """3 canaux : image, disque (tache gaussienne), composante candidate."""
    ctr = Ps[b].float()
    d2 = (yy[None] - ctr[:, 0, None, None]) ** 2 + (xx[None] - ctr[:, 1, None, None]) ** 2
    disc = torch.exp(-d2 / (2 * 8.0 ** 2))
    return torch.stack([Xs[b].float() / 255, disc, Cs[b].float()], 1)


def augment(x, y):
    k = np.random.randint(4)
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if np.random.rand() < 0.5:
        x, y = x.flip(3), y.flip(3)
    return x, y


def masked_loss(logits, y, c):
    """BCE sur les pixels de la candidate seulement + Dice soft sur la sortie masquée."""
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    bce = (bce * c).sum() / c.sum().clamp(min=1)
    p = torch.sigmoid(logits) * c
    inter = (p * y).sum(dim=(1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)).mean()
    return bce + dice


# ---------- modèle : U-Net à 6 niveaux ----------
class Block(nn.Module):
    def __init__(self, ci, co, dil=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=dil, dilation=dil, bias=False), nn.GroupNorm(8, co), nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=dil, dilation=dil, bias=False), nn.GroupNorm(8, co), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet6(nn.Module):
    def __init__(self, c_in=3, widths=(32, 64, 128, 256, 256, 256)):
        super().__init__()
        self.down, c = nn.ModuleList(), c_in
        for i, w in enumerate(widths):
            self.down.append(Block(c, w, dil=2 if i == len(widths) - 1 else 1))
            c = w
        self.upconv, self.up = nn.ModuleList(), nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.upconv.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.up.append(Block(2 * w, w))
            c = w
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for u, blk in zip(self.upconv, self.up):
            x = blk(torch.cat([u(x), skips.pop()], 1))
        return self.head(x)


@torch.no_grad()
def predict_probs(model, idx, Xs, Cs, Ps, bs=32):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device=device)
        x = make_input(b, Xs, Cs, Ps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(x).float())
        out.append((p * x[:, 2:3]).squeeze(1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_tta(model, idx, Xs, Cs, Ps, bs=16):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device=device)
        x, acc = make_input(b, Xs, Cs, Ps), 0
        for k in range(4):
            for f in (False, True):
                xt = torch.rot90(x, k, (2, 3))
                xt = xt.flip(3) if f else xt
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.sigmoid(model(xt).float())
                p = p.flip(3) if f else p
                acc = acc + torch.rot90(p, -k, (2, 3))
        out.append((acc / 8 * x[:, 2:3]).squeeze(1).cpu().numpy())
    return np.concatenate(out)


# ---------- entraînement ----------
model = UNet6().to(device)
log(f"paramètres : {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M | époques : {EPOCHS}")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(idx_tr) // BS))

best = 0.0
for ep in range(EPOCHS):
    model.train()
    t = time.time()
    losses = []
    order = np.random.permutation(idx_tr)
    for i in range(0, len(order) - BS + 1, BS):
        b = torch.as_tensor(order[i:i + BS], device=device)
        x, y = augment(make_input(b, Xg, Cg, Pg), Yg[b].float().unsqueeze(1))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
        loss = masked_loss(logits, y, x[:, 2:3])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    d = dice_score(predict_probs(model, idx_val, Xg, Cg, Pg) > 0.5, Y[idx_val])
    mark = ""
    if d > best:
        best, mark = d, "  *"
        torch.save(model.state_dict(), SAVE / "elagage_d4_best.pt")
    log(f"époque {ep + 1:2d}/{EPOCHS} : loss={np.mean(losses):.4f}  Dice val={d:.4f}  ({time.time() - t:.0f} s){mark}")

# ---------- évaluation finale : TTA + choix du post-traitement ----------
model.load_state_dict(torch.load(SAVE / "elagage_d4_best.pt"))
pv = predict_tta(model, idx_val, Xg, Cg, Pg)
Gv = Y[idx_val].astype(bool)
res = {None: dice_score(pv > 0.5, Gv)}
for dil in (4, 5, 8):
    res[dil] = dice_score(np.stack([keep_disc(p > 0.5, tuple(c), dil) for p, c in zip(pv, C_ctr[idx_val])]), Gv)
for dil, s in res.items():
    log(f"TTA, post-traitement {dil} : Dice val = {s:.4f}")
best_d = max(res, key=res.get)
log(f"retenu : post-traitement {best_d} -> {res[best_d]:.4f}  (candidate seule : {base:.4f})")

# ---------- soumission ----------
Xtg, Ttg, Ptg = (torch.from_numpy(a).to(device) for a in (X_test, T, T_ctr))
pt = predict_tta(model, np.arange(len(X_test)), Xtg, Ttg, Ptg) > 0.5
if best_d is not None:
    pt = np.stack([keep_disc(p, tuple(c), best_d) for p, c in zip(pt, T_ctr)])
save_submission(pt, str(SAVE / "submission_d4.zip"), expected_shape=X_test.shape)
log("terminé.")
