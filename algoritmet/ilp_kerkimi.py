"""ILP (set cover i pjesshëm me kapacitet) me HiGHS përmes scipy.optimize.milp.

Ekzekutimi:  python algoritmet/ilp_kerkimi.py [E] [K] [koha_s] [dalja]
             p.sh.  python algoritmet/ilp_kerkimi.py 120 33 300
  E      gabime të lejuara (pika "1" të pambuluara), parazgjedhur 120
  K      kufi i sipërm për numrin e anijeve (ndihmon zgjidhësin), parazgjedhur 33
  koha   kufiri i kohës për HiGHS në sekonda, parazgjedhur 300
  dalja  ku ruhet zgjidhja, parazgjedhur solutions/ilp_x_riprodhim.npy
         (nuk mbishkruan solutions/ilp_x.npy, zgjidhjen e ruajtur me 31 anije)

Modeli:  min sum_c y_c
         sum_{c mbulon p} y_c + s_p >= 1   për çdo pikë p me y = 1   (1260 kushte)
         sum_p s_p <= E                                             (toleranca)
         sum_{c në orbitën o} y_c <= 5      për çdo orbitë o          (kapaciteti)
         sum_c y_c <= K                                             (opsional)
         y_c në {0,1},  0 <= s_p <= 1  (s_p mund të jetë e vazhdueshme: për y të plotë del 0/1)
Kërkon rreth 1–1.5 GB RAM.
"""
import os
import sys
from pathlib import Path

# dosja kryesore e projektit: skripti punon nga çdo dosje (p.sh. python algoritmet/kerkimi.py)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import json
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from esa_code.lta_udp import udp
import kandidatet as kd


def nderto_modelin(orb, P, E, K):
    C = len(orb)
    # matrica e mbulimit: rreshtat = pikat "1", kolonat = kandidatët
    masks = np.unpackbits(P, axis=1)[:, :len(kd.T)].astype(bool)
    A = sp.csr_matrix(masks[:, kd.TARGET]).T.tocsr()
    del masks
    NP = A.shape[0]
    print(f"Variabla: {C} y + {NP} s | jo-zero në mbulim: {A.nnz}")

    mbulimi = sp.hstack([A, sp.eye(NP)], format="csr")
    toleranca = sp.hstack([sp.csr_matrix((1, C)), sp.csr_matrix(np.ones((1, NP)))], format="csr")
    orbitat, inv = np.unique(orb, return_inverse=True)
    kapaciteti = sp.hstack([sp.csr_matrix((np.ones(C), (inv, np.arange(C))), shape=(len(orbitat), C)),
                            sp.csr_matrix((len(orbitat), NP))], format="csr")
    kushtet = [LinearConstraint(mbulimi, 1, np.inf),
               LinearConstraint(toleranca, 0, E),
               LinearConstraint(kapaciteti, 0, kd.M)]
    if K is not None:
        kufiri = sp.hstack([sp.csr_matrix(np.ones((1, C))), sp.csr_matrix((1, NP))], format="csr")
        kushtet.append(LinearConstraint(kufiri, 0, K))
    c = np.concatenate([np.ones(C), np.zeros(NP)])
    integ = np.concatenate([np.ones(C), np.zeros(NP)])
    return c, kushtet, integ


def main():
    E = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 33
    koha = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
    dalja = sys.argv[4] if len(sys.argv) > 4 else "solutions/ilp_x_riprodhim.npy"

    orb, ph, _, P = kd.gjenero_kandidatet()
    c, kushtet, integ = nderto_modelin(orb, P, E, K)
    C = len(orb)

    # 1) relaksimi linear -> kufi i poshtëm
    t0 = time.time()
    lp = milp(c, constraints=kushtet[:3], integrality=np.zeros_like(integ), bounds=Bounds(0, 1))
    if lp.x is not None:
        print(f"Relaksimi LP: {lp.fun:.3f} -> çdo zgjidhje e plotë ka >= {int(np.ceil(lp.fun - 1e-6))} anije "
              f"(brenda kandidatëve) | {time.time() - t0:.1f} s")

    # 2) ILP me kufi kohe
    t0 = time.time()
    res = milp(c, constraints=kushtet, integrality=integ, bounds=Bounds(0, 1),
               options={"time_limit": koha, "disp": False})
    print(f"HiGHS: {res.message} | {time.time() - t0:.1f} s")
    if getattr(res, "mip_dual_bound", None) is not None:
        print("Kufiri i poshtëm i HiGHS:", res.mip_dual_bound)
    if res.x is None:
        print(f"Nuk u gjet zgjidhje me <= {K} anije brenda {koha:.0f} s.")
        return

    zgjedhur = list(np.where(res.x[:C] > 0.5)[0])
    x = kd.nderto_x(orb, ph, zgjedhur)
    _, n_ships, mse = udp.fitness(x, postprocess=True)
    dro, lyap, axial = kd.per_familje(x)
    print("Anije:", n_ships, "| MSE:", mse, "| e vlefshme:", mse <= udp.mse_thresh)
    print("DRO:", dro, "| Lyapunov:", lyap, "| Axial:", axial)

    os.makedirs(os.path.dirname(dalja) or ".", exist_ok=True)
    np.save(dalja, x)
    cifte = [[int(orb[k]), float(ph[k])] for k in zgjedhur]
    with open(dalja.replace(".npy", "_cifte.json"), "w") as f:
        json.dump(cifte, f)
    print("U ruajt:", dalja)


if __name__ == "__main__":
    main()
