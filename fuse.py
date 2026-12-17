"""Combine le U-Net (modèle A) et le traceur de tirets, puis écrit la soumission.

1. Prédit la validation et le test avec le U-Net (TTA) et avec le traceur.
2. Compare sur la validation : U-Net seul, traceur seul, et la fusion (quand les deux
   masques sont d'accord on garde le U-Net, plus précis au pixel ; sinon on suit le
   traceur, sauf s'il hésite entre deux chemins, auquel cas on garde le U-Net).
3. Applique la meilleure règle au test et écrit submission_fusion.zip.

Usage : python fuse.py            (GPU nécessaire pour le U-Net)
        python fuse.py --sans-unet (traceur seul, CPU)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import tracer
from pathfinder_data import dice_score, load_test, load_train, save_submission

SAVE = Path("../bucket") if Path("../bucket").exists() else Path(".")
UNET = SAVE / "elagage_d4_best.pt"
N_JOBS = min(8, os.cpu_count() or 1)
SANS_UNET = "--sans-unet" in sys.argv

X, Y = load_train()
X_test = load_test()
perm = np.random.default_rng(0).permutation(len(X))
idx_val = perm[:500]
Xv, Gv = X[idx_val], Y[idx_val].astype(bool)


def _trace_one(img):
    if tracer.MODEL is None:
        tracer.load_model(SAVE / "tracer_model.pkl")
    segs, c, sc = tracer.trace(img)
    return tracer.render(img, segs, c, thick=5, disc_r=7), tracer.LAST_MARGIN


def trace_all(images):
    """Masques du traceur + sa marge de confiance (écart avec le meilleur chemin concurrent)."""
    with Pool(N_JOBS) as pool:
        res = pool.map(_trace_one, list(images), chunksize=10)
    return np.stack([r[0] for r in res]), np.array([r[1] for r in res])


def per_image(P, G):
    return np.array([dice_score(p, g) for p, g in zip(P, G)])


def unet_masks(images):
    import torch
    from pf_common import keep_disc, load_model, predict_tta, prepare
    ctr, C = prepare(images, dil=4)
    Xg, Cg, Pg = (torch.from_numpy(a).to("cuda") for a in (images, C, ctr))
    model = load_model(str(UNET))
    probs = predict_tta(model, np.arange(len(images)), Xg, Cg, Pg)
    del model, Xg, Cg, Pg
    torch.cuda.empty_cache()
    return np.stack([keep_disc(p > 0.5, tuple(c), 4) for p, c in zip(probs, ctr)])


def fuse(U, T, M, marge_min, accord=0.8):
    """D'accord -> U-Net (précision au pixel). En désaccord -> traceur s'il est sûr de lui
    (marge >= marge_min), sinon U-Net. marge_min = 0 : toujours le traceur en cas de désaccord."""
    out = np.empty_like(U)
    for k, (u, t, m) in enumerate(zip(U, T, M)):
        if dice_score(u, t) >= accord or m < marge_min:
            out[k] = u
        else:
            out[k] = t
    return out


if __name__ == "__main__":
    t0 = time.time()
    Tv, Mv = trace_all(Xv)
    dT = per_image(Tv, Gv)
    print(f"traceur seul : Dice val {dT.mean():.4f} | images ratées (< 0,8) : {(dT < 0.8).sum()}"
          f"  ({time.time() - t0:.0f} s)", flush=True)
    if SANS_UNET:
        sys.exit()

    Uv = unet_masks(Xv)
    dU = per_image(Uv, Gv)
    print(f"U-Net seul   : Dice val {dU.mean():.4f} | images ratées (< 0,8) : {(dU < 0.8).sum()}", flush=True)
    print(f"ratées par les deux : {((dU < 0.8) & (dT < 0.8)).sum()} | par le U-Net seulement : "
          f"{((dU < 0.8) & (dT >= 0.8)).sum()} | par le traceur seulement : {((dU >= 0.8) & (dT < 0.8)).sum()}")

    desacc = np.array([dice_score(u, t) < 0.8 for u, t in zip(Uv, Tv)])
    print(f"désaccords U-Net / traceur : {desacc.sum()} images ; le traceur a raison sur "
          f"{(desacc & (dT >= 0.8)).sum()}, le U-Net sur {(desacc & (dU >= 0.8)).sum()}")
    res = {}
    for mm in (0.0, 1.0, 2.0, 3.0):
        d = per_image(fuse(Uv, Tv, Mv, mm), Gv)
        res[mm] = d.mean()
        print(f"fusion, marge minimale du traceur {mm:.0f} : Dice val {d.mean():.4f} | ratées : {(d < 0.8).sum()}")
    # peu de désaccords en validation : on ne quitte la règle simple (marge 0) que pour un gain net
    best = max(res, key=res.get)
    if res[best] - res[0.0] < 0.002:
        best = 0.0
    print(f"retenu : marge minimale {best:.0f} -> Dice val {res[best]:.4f}", flush=True)

    Tt, Mt = trace_all(X_test)
    Ut = unet_masks(X_test)
    pred = fuse(Ut, Tt, Mt, best)
    save_submission(pred, str(SAVE / "submission_fusion.zip"), expected_shape=X_test.shape)
    print(f"terminé en {time.time() - t0:.0f} s")
