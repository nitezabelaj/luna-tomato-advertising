"""Eksperimentet E1 (toleranca) dhe E2 (familjet e orbitave) me lakmitar + heqje.

"""
import os
import sys
from pathlib import Path

# dosja kryesore e projektit: skripti punon nga çdo dosje (p.sh. python algoritmet/kerkimi.py)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import csv
import time
import numpy as np
from esa_code.lta_udp import udp
import kandidatet as kd


def provo(orb, ph, P, max_err):
    t0 = time.time()
    chosen = kd.lakmitar(orb, P, max_err - 20)
    t1 = time.time()
    mbeten = kd.heqje(P, chosen, max_err)
    t2 = time.time()
    x = kd.nderto_x(orb, ph, mbeten)
    _, n_ships, mse = udp.fitness(x, postprocess=True)
    return int(n_ships), round(float(mse), 4), bool(mse <= udp.mse_thresh), round(t1 - t0, 1), round(t2 - t1, 1)


def main():
    orb, ph, fam, P = kd.gjenero_kandidatet()
    rreshta = []

    # E1: të gjitha familjet, ndryshon toleranca
    for max_err in (0, 60, 120, 135):
        r = provo(orb, ph, P, max_err)
        rreshta.append(("E1", "DRO+Lyapunov+Axial", max_err, len(orb)) + r)
        print(rreshta[-1])

    # E2: max_err = 120, vetëm familjet e treguara
    for emri, fams in (("DRO", [0]), ("Lyapunov", [1]), ("Axial", [2]), ("DRO+Lyapunov", [0, 1])):
        k = np.isin(fam, fams)
        r = provo(orb[k], ph[k], P[k], 120)
        rreshta.append(("E2", emri, 120, int(k.sum())) + r)
        print(rreshta[-1])

    with open("rezultatet/rezultatet_riprodhim.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eksperimenti", "familjet", "max_err", "kandidate", "anije", "mse",
                    "e_vlefshme", "koha_lakmitare_s", "koha_pastrim_s"])
        w.writerows(rreshta)
    print("U ruajt rezultatet/rezultatet_riprodhim.csv")


if __name__ == "__main__":
    main()
