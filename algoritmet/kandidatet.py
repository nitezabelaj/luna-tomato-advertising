"""Biblioteka e përbashkët: pllakat, kandidatët (orbitë, fazë), lakmitari dhe heqja e tepërtave.

Përdoret nga kerkimi.py, eksperimente.py dhe ilp_kerkimi.py (në të njëjtën dosje).
"""
import time
import numpy as np
from esa_code.lta_udp import udp

T = udp.t
DT = T[1] - T[0]
TARGET = udp.target_signal > 0.5          # sinjali i synuar si boolean
NT = int(TARGET.sum())                     # 1260 pika "1"
M = udp.max_per_orbit                      # 5 anije për orbitë
ND, NL, NA = udp.num_dro, udp.num_lyap, udp.num_axial
N = udp.num_orbits                         # 779 orbita
TWO_PI = 2 * np.pi
WIN = int(round(udp.width / DT))           # 10 mostra për një dritare
MIN_COV = 15                               # mbulimi minimal i një kandidati
POP = np.array([bin(k).count("1") for k in range(256)], dtype=np.uint16)

FAMILJET = ("DRO", "Lyapunov", "Axial")


def pllakat():
    """Ndan çdo puls të sinjalit në pllaka 10-pikëshe; kthen indekset e fillimit."""
    pulses, i = [], 0
    while i < len(TARGET):
        if TARGET[i]:
            j = i
            while j < len(TARGET) and TARGET[j]:
                j += 1
            pulses.append((i, j))
            i = j
        else:
            i += 1
    return [s for a, b in pulses for s in range(a, b, WIN)]


def _win(centers, f):
    return udp._repeating_box_window(T[None, :], centers[:, None], f) > 0.5


def maske(p, f1, f2=None):
    """Maskat boolean (një rresht për çdo fazë p) sipas formulave të kodit zyrtar."""
    m = _win((TWO_PI - p) / TWO_PI / f1, f1)
    if f2 is not None:
        m = m | _win((p + np.pi) / f2, f2)
    return m


def gjenero_kandidatet(verbose=True):
    """Kthen (orb, faza, familja, P): orbita globale, faza, familja (0/1/2) dhe maskat e paketuara.

    Mbahen vetëm kandidatët me zero pika false dhe mbulim >= MIN_COV pika.
    """
    t0 = time.time()
    tiles = pllakat()
    c_nd = np.array([(s + (WIN - 1) / 2) * DT * 24 * 3600 / udp.TU for s in tiles])
    orb_l, ph_l, fam_l, pack_l = [], [], [], []

    def shto(g, fam, p, m):
        fp = (m & ~TARGET[None, :]).sum(axis=1)
        cov = (m & TARGET[None, :]).sum(axis=1)
        keep = (fp == 0) & (cov >= MIN_COV)
        if keep.any():
            k = int(keep.sum())
            orb_l.append(np.full(k, g))
            ph_l.append(p[keep])
            fam_l.append(np.full(k, fam))
            pack_l.append(np.packbits(m[keep], axis=1))

    for i in range(ND):
        f = udp.frequencies_dro[i]
        p = (TWO_PI * (1 - c_nd * f)) % TWO_PI
        shto(i, 0, p, maske(p, f))

    for fam, n, off, fr in ((1, NL, ND, udp.frequencies_lyap),
                            (2, NA, ND + NL, udp.frequencies_axial)):
        for i in range(n):
            f1, f2 = fr[i], fr[n + i]
            pA = (TWO_PI * (1 - c_nd * f1)) % TWO_PI          # dritarja 1 në qendër të pllakës
            base = c_nd * f2 - np.pi                           # dritarja 2: (p + pi) / f2 = c
            pB = ((base % 1.0)[:, None] + np.arange(7)[None, :]).ravel()
            pB = pB[pB < TWO_PI]
            p = np.concatenate([pA, pB])
            shto(off + i, fam, p, maske(p, f1, f2))
        if verbose:
            print("Mbaroi familja:", FAMILJET[fam])

    orb = np.concatenate(orb_l)
    ph = np.concatenate(ph_l)
    fam = np.concatenate(fam_l)
    P = np.vstack(pack_l)
    if verbose:
        print(f"Pllaka: {len(tiles)} | kandidatë: {len(orb)} | koha: {time.time() - t0:.1f} s")
    return orb, ph, fam, P


def lakmitar(orb, P, stop_err, verbose=False):
    """Zgjedh në çdo hap kandidatin që mbulon më shumë pika të pambuluara (me < M anije në orbitë)."""
    covered = np.zeros(P.shape[1], dtype=np.uint8)
    cnt = np.zeros(N, dtype=int)
    chosen = []
    while True:
        gain = POP[P & ~covered[None, :]].sum(axis=1)
        gain[cnt[orb] >= M] = 0
        k = int(np.argmax(gain))
        if gain[k] == 0:
            break
        chosen.append(k)
        covered |= P[k]
        cnt[orb[k]] += 1
        mbetur = NT - int(POP[covered].sum())
        if verbose and len(chosen) % 10 == 0:
            print("Anije:", len(chosen), "| pika të pambuluara:", mbetur)
        if mbetur <= stop_err:
            break
    return chosen


def gabime(counts):
    """Numri i pikave "1" të pambuluara (pikat false janë 0 nga ndërtimi)."""
    return int(np.sum(TARGET & (counts == 0)))


def heqje(P, chosen, max_err):
    """Heq anijet e tepërta derisa gabimet të mos kalojnë max_err; kthen kandidatët që mbeten."""
    masks = np.unpackbits(P[chosen], axis=1)[:, :len(T)].astype(bool)
    counts = masks.sum(axis=0)
    active = list(range(len(chosen)))
    ndryshoi = True
    while ndryshoi:
        ndryshoi = False
        unik = {j: int((masks[j] & (counts == 1)).sum()) for j in active}
        for j in sorted(active, key=lambda j: unik[j]):
            c2 = counts - masks[j]
            if gabime(c2) <= max_err:
                counts = c2
                active.remove(j)
                ndryshoi = True
                break
    return [chosen[j] for j in active]


def nderto_x(orb, ph, zgjedhur):
    """Ndërton vektorin zyrtar x = [sel (N), faza (5N)] nga kandidatët e zgjedhur."""
    sel = np.zeros(N)
    phs = np.zeros(N * M)
    for k in zgjedhur:
        g = orb[k]
        phs[g * M + int(sel[g])] = ph[k]
        sel[g] += 1
    return np.concatenate([sel, phs])


def per_familje(x):
    """Kthen numrin e anijeve DRO, Lyapunov dhe Axial në x."""
    sel = x[:N]
    return int(sel[:ND].sum()), int(sel[ND:ND + NL].sum()), int(sel[ND + NL:].sum())
