"""Traceur de tirets pour le défi Pathfinder.

Part du disque et suit le serpent tiret par tiret, en utilisant la géométrie
du générateur : tirets droits de longueur fixe, charnière entre deux tirets
consécutifs, virage limité, nombre de tirets fixe. Recherche en faisceau.
Chaque candidat « tiret suivant » est noté par un petit classifieur appris sur
les masques d'entraînement (ou, à défaut, par un score écrit à la main).
"""
import pickle

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

# Géométrie mesurée sur les masques d'entraînement
DASH = 20.0        # étendue d'un tiret en pixels
HINGE = 2.8        # charnière : début du tiret suivant ≈ fin + HINGE·θ + HINGE·φ
STICK = 19.9       # distance du centre du disque au bout du premier tiret
N_DASH = 14        # longueur maximale du chemin, premier tiret (collé au disque) compris
MAX_TURN = 50.0    # virage maximal entre deux tirets (degrés)

P = dict(turn_step=2.5, jitter=2, w_pos=0.04, w_turn=0.6, w_gap=0.6, min_sup=0.55,
         n_cand=6, per_state=4, beam=30, first_k=4, p_none=0.01)
P.update(jitter=4, min_sup=0.4)
MODEL = None       # classifieur des candidats (voir load_model)

FEATURES = ["hand", "sup", "supmin", "pre", "post", "turn", "jit", "along", "perp",
            "length", "clean", "dphi", "rank", "ncand", "gap_mid",
            "sup_rel", "turn_rel", "perp_rel", "hand_rel"]


def load_model(path):
    global MODEL
    with open(path, "rb") as fh:
        MODEL = pickle.load(fh)


def disc_center(img):
    return np.unravel_index(ndi.distance_transform_edt(img > 127).argmax(), img.shape)


def _sample(f, pts):
    v = map_coordinates(f, [pts[..., 0].ravel(), pts[..., 1].ravel()], order=1, mode="constant")
    return v.reshape(pts.shape[:-1])


def _unit(a):
    a = np.asarray(a, float)
    return np.stack([np.sin(a), np.cos(a)], -1)        # (dy, dx)


def first_dashes(f, c, k):
    ang = np.radians(np.arange(0, 360, 2.0))
    u = _unit(ang)
    t = np.arange(5.0, 19.0)
    v = _sample(f, np.asarray(c, float)[None, None, :] + t[None, :, None] * u[:, None, :])
    s = 0.5 * v.mean(1) + 0.5 * v.min(1)                # collé au disque : pas de trou
    loc = (s >= np.roll(s, 1)) & (s >= np.roll(s, -1)) & (s > P["min_sup"])
    idx = np.nonzero(loc)[0]
    idx = idx[np.argsort(-s[idx])][:k]
    return [(float(s[i]), ang[i]) for i in idx]


def refine(f, q, phi):
    """Ajuste un tiret candidat : angle (centroïde transverse) et extrémités (profil axial)."""
    u = _unit(phi); n = np.array([-u[1], u[0]])
    t = np.arange(3.0, 18.0, 2.0); sv = np.arange(-3.0, 3.01, 0.5)
    pts = q[None, None, :] + t[:, None, None] * u[None, None, :] + sv[None, :, None] * n[None, None, :]
    w = _sample(f, pts) + 1e-6
    off = (w * sv[None, :]).sum(1) / w.sum(1)
    a, b = np.polyfit(t, off, 1)
    a = float(np.clip(a, -0.2, 0.2))
    phi2 = phi + np.arctan(a); u2 = _unit(phi2)
    q2 = q + b * n
    ta = np.arange(-6.0, 28.01, 0.5)
    on = _sample(f, q2[None, :] + ta[:, None] * u2[None, :]) > 0.5
    mid = int(np.argmin(np.abs(ta - 10.0)))
    if not on[mid]:
        return q, q + DASH * u, float(phi), 0.0
    lo = mid
    while lo > 0 and on[lo - 1]:
        lo -= 1
    hi = mid
    while hi < len(ta) - 1 and on[hi + 1]:
        hi += 1
    t0, t1 = ta[lo], ta[hi]
    clean = float(DASH - 3 < (t1 - t0) < DASH + 3)
    if not clean:          # croisement : on garde la longueur nominale
        if abs(t0) <= 2.5:
            t1 = t0 + DASH
        elif abs(t1 - DASH) <= 2.5:
            t0 = t1 - DASH
        else:
            t0, t1 = 0.0, DASH
    return q2 + t0 * u2, q2 + t1 * u2, float(phi2), clean


def candidates(f, e, th):
    """Candidats pour le tiret suivant, avec leurs caractéristiques."""
    d = np.radians(np.arange(-MAX_TURN, MAX_TURN + 1e-6, P["turn_step"]))
    phi = th + d
    uph = _unit(phi)
    ut = _unit(th)
    q0 = e[None, :] + HINGE * ut[None, :] + HINGE * uph
    j = np.arange(-P["jitter"], P["jitter"] + 1, 1.0)
    dq = np.stack(np.meshgrid(j, j, indexing="ij"), -1).reshape(-1, 2)
    q = q0[:, None, :] + dq[None, :, :]
    t = np.arange(0.0, DASH + 0.01, 1.0)
    v = _sample(f, q[:, :, None, :] + t[None, None, :, None] * uph[:, None, None, :])
    sup = v.mean(-1)
    pre = _sample(f, q - 2.0 * uph[:, None, :])
    score = (sup - P["w_gap"] * pre - P["w_pos"] * (dq ** 2).sum(-1)[None, :]
             - P["w_turn"] * (d[:, None] / np.radians(MAX_TURN)) ** 2)
    ar = np.arange(len(d))
    jb = score.argmax(1)
    best, bsup = score[ar, jb], sup[ar, jb]
    loc = (best >= np.r_[-9, best[:-1]]) & (best >= np.r_[best[1:], -9]) & (bsup > P["min_sup"])
    idx = np.nonzero(loc)[0]
    idx = idx[np.argsort(-best[idx])][: P["n_cand"]]
    nt = np.array([-ut[1], ut[0]])
    out = []
    for r, i in enumerate(idx):
        a, b, ph, clean = refine(f, q[i, jb[i]], float(phi[i]))
        up = _unit(ph)
        rel = a - e
        mid_gap = _sample(f, ((e + a) / 2)[None, :])[0]
        post = _sample(f, (b + 2.0 * up)[None, :])[0]
        feat = dict(hand=float(best[i]), sup=float(bsup[i]), supmin=float(v[i, jb[i]].min()),
                    pre=float(pre[i, jb[i]]), post=float(post),
                    turn=float(abs(np.degrees(np.arctan2(np.sin(ph - th), np.cos(ph - th))))),
                    jit=float(np.hypot(*dq[jb[i]])), along=float(rel @ ut), perp=float(abs(rel @ nt)),
                    length=float(np.hypot(*(b - a))), clean=clean, dphi=float(abs(ph - phi[i])),
                    rank=float(r), ncand=float(len(idx)), gap_mid=float(mid_gap))
        out.append(dict(a=a, b=b, phi=ph, feat=feat))
    # comparaison avec les autres candidats du même point : c'est là que se joue le choix de branche
    for k, rel in (("sup", max), ("turn", min), ("perp", min), ("hand", max)):
        if out:
            ref = rel(c["feat"][k] for c in out)
            for c in out:
                c["feat"][k + "_rel"] = c["feat"][k] - ref
    return out


def score_all(cand_lists):
    flat = [c for cl in cand_lists for c in cl]
    if not flat:
        return
    if MODEL is not None:
        Xf = np.array([[c["feat"][k] for k in FEATURES] for c in flat])
        p = MODEL.predict_proba(Xf)[:, 1]
        for c, pi in zip(flat, p):
            c["p"] = float(np.clip(pi, 1e-3, 1 - 1e-3))
        for cl in cand_lists:                       # normalisé entre les candidats d'un même état
            tot = sum(c["p"] for c in cl) + P["p_none"]
            for c in cl:
                c["score"] = float(np.log(c["p"] / tot))
    else:
        for c in flat:
            c["score"] = c["feat"]["hand"]
    for cl in cand_lists:
        cl.sort(key=lambda c: -c["score"])


def trace(img, log=None, oracle=None):
    """Renvoie (segments, centre du disque, score). segments = liste de (début, fin)."""
    f = img.astype(np.float32) / 255.0
    c = np.array(disc_center(img), float)
    beam = []
    for s0, a in first_dashes(f, c, P["first_k"]):
        u = _unit(a)
        beam.append((s0 if MODEL is None else 0.0, [(c, c + STICK * u)], c + STICK * u, a))
    if oracle is not None:
        beam = [b for b in beam if oracle(dict(a=c + 6.0 * _unit(b[3]), b=b[2]))][:1]
    if not beam:
        return [], c, -1.0
    done = []
    for _ in range(N_DASH - 1):
        nb = []
        all_c = [candidates(f, e, th) for _, _, e, th in beam]
        if oracle is not None:              # collecte : on suit le vrai serpent
            for cl in all_c:
                for cd in cl:
                    cd["label"] = oracle(cd)
                log.extend(all_c[0])
            good = [cd for cd in all_c[0] if cd["label"]]
            if not good:
                break
            cd = max(good, key=lambda z: z["feat"]["sup"])
            sc, segs, e, th = beam[0]
            beam = [(0.0, segs + [(cd["a"], cd["b"])], cd["b"], cd["phi"])]
            continue
        score_all(all_c)
        for (sc, segs, e, th), cands in zip(beam, all_c):
            if len(segs) >= N_DASH - 1:           # le serpent peut s'arrêter ici
                done.append((sc, segs))
            if not cands:
                if len(segs) < N_DASH - 1:
                    done.append((sc - 5.0 * (N_DASH - 1 - len(segs)), segs))
                continue
            for cd in cands[: P["per_state"]]:
                nb.append((sc + cd["score"], segs + [(cd["a"], cd["b"])], cd["b"], cd["phi"]))
        if not nb:
            break
        nb.sort(key=lambda z: -z[0])
        beam = nb[: P["beam"]]
    done += [(sc, segs) for sc, segs, _, _ in beam]
    done.sort(key=lambda z: -z[0])
    sc, segs = done[0]
    # confiance : écart avec le meilleur chemin qui diverge dans les 4 premiers tirets
    alt = [d for d in done[1:] if _diverge(d[1], segs, 4)]
    global LAST_MARGIN
    LAST_MARGIN = sc - alt[0][0] if alt else 99.0
    return segs, c, sc


LAST_MARGIN = 99.0


def _diverge(s1, s2, k):
    for (a1, b1), (a2, b2) in zip(s1[:k], s2[:k]):
        if np.hypot(*(b1 - b2)) > 4.0:
            return True
    return len(s1) < k or len(s2) < k


def render(img, segs, c, thick=5, disc_r=7, ext=0.0):
    canvas = np.zeros(img.shape, np.uint8)
    for a, b in segs:
        u = (b - a) / max(np.hypot(*(b - a)), 1e-6)
        a, b = a - ext * u, b + ext * u
        cv2.line(canvas, (int(round(a[1])), int(round(a[0]))), (int(round(b[1])), int(round(b[0]))), 1, thick)
    cv2.circle(canvas, (int(round(c[1])), int(round(c[0]))), disc_r, 1, -1)
    return (img > 127) & canvas.astype(bool)


def predict(img):
    segs, c, sc = trace(img)
    return render(img, segs, c), sc
