"""Entraîne le classifieur des candidats du traceur (CPU, environ 2 minutes).

Pour chaque image d'entraînement (validation exclue, même découpage que le
starter), on suit le vrai serpent depuis le disque et on enregistre tous les
candidats « tiret suivant » proposés à chaque étape, avec leur étiquette
(appartient ou non au bon serpent). Un HistGradientBoostingClassifier apprend
ensuite à les distinguer.

Usage : python train_tracer.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_score

import tracer
from pathfinder_data import load_train

SAVE = Path("../bucket") if Path("../bucket").exists() else Path(".")
N_JOBS = min(8, os.cpu_count() or 1)

X, Y = load_train()
perm = np.random.default_rng(0).permutation(len(X))
idx_tr = perm[500:]


def collect(i):
    g = ndi.binary_dilation(Y[i].astype(bool), iterations=1)

    def oracle(c):
        t = np.linspace(0.15, 0.85, 9)
        pts = c["a"][None] + t[:, None] * (c["b"] - c["a"])[None]
        pi = np.clip(np.round(pts).astype(int), 0, 511)
        return bool(g[pi[:, 0], pi[:, 1]].mean() >= 0.6)

    log = []
    tracer.trace(X[i], log=log, oracle=oracle)
    return [[c["feat"][k] for k in tracer.FEATURES] + [float(c["label"]), float(i)] for c in log]


if __name__ == "__main__":
    t0 = time.time()
    with Pool(N_JOBS) as pool:
        rows = [r for rr in pool.map(collect, idx_tr, chunksize=20) for r in rr]
    R = np.array(rows)
    Xf, y, grp = R[:, :-2], R[:, -2].astype(int), R[:, -1]
    print(f"{len(y)} candidats ({(y == 0).sum()} négatifs) en {time.time() - t0:.0f} s", flush=True)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                           l2_regularization=1.0, class_weight="balanced")
    auc = cross_val_score(model, Xf, y, groups=grp, cv=GroupKFold(3), scoring="roc_auc")
    print("AUC (validation croisée par image) :", auc.round(4), flush=True)
    model.fit(Xf, y)
    with open(SAVE / "tracer_model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    print("classifieur enregistré dans", (SAVE / "tracer_model.pkl").resolve())
