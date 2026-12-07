"""Vlerëson me udp.fitness (kodi zyrtar i ESA-s) çdo zgjidhje në solutions/.

Ekzekutimi:  python verifikimi/verifiko.py
Kontrollon se çdo zgjidhje ka gjatësinë e duhur, <= 5 anije për orbitë, MSE <= 0.05
dhe numrin e pritur të anijeve. Dështon me AssertionError nëse diçka nuk përputhet.
"""
import os
import sys
from pathlib import Path

# dosja kryesore e projektit: skripti punon nga çdo dosje (p.sh. python algoritmet/kerkimi.py)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import glob
import json
import numpy as np
from esa_code.lta_udp import udp

N, M = udp.num_orbits, udp.max_per_orbit

# numri i pritur i anijeve për zgjidhjet e ruajtura në repo
PRITET = {
    "baseline_x.npy": 126,
    "kerkimi_x.npy": 34,
    "ilp_x.npy": 31,
}


def kontrollo(emri, x):
    assert len(x) == N + N * M, f"{emri}: gjatësia {len(x)} != {N + N * M}"
    sel = x[:N]
    assert np.all(sel == np.round(sel)) and sel.min() >= 0 and sel.max() <= M, f"{emri}: sel i pavlefshëm"
    _, n_ships, mse = udp.fitness(x, postprocess=True)
    ok = mse <= udp.mse_thresh
    print(f"{emri:28s} anije {int(n_ships):4d} | MSE {mse:.4f} | e vlefshme: {ok}")
    return int(n_ships), mse, ok


def main():
    print(f"Mostra: {len(udp.t)} | pika '1': {int((udp.target_signal > 0.5).sum())} | "
          f"kufiri MSE: {udp.mse_thresh}\n")
    gabime = 0
    for path in sorted(glob.glob("solutions/*.npy")):
        emri = os.path.basename(path)
        n, mse, ok = kontrollo(emri, np.load(path))
        if not ok or (emri in PRITET and n != PRITET[emri]):
            print(f"   !! {emri}: pritej {PRITET.get(emri)} anije dhe MSE <= 0.05")
            gabime += 1

    # rindërtimi i zgjidhjes ILP nga çiftet [orbita, faza]
    if os.path.exists("solutions/ilp_cifte.json"):
        cifte = json.load(open("solutions/ilp_cifte.json"))
        sel, phs = np.zeros(N), np.zeros(N * M)
        for o, p in cifte:
            phs[o * M + int(sel[o])] = p
            sel[o] += 1
        n, mse, ok = kontrollo("ilp_cifte.json (rindërtim)", np.concatenate([sel, phs]))
        if not ok or n != PRITET["ilp_x.npy"]:
            gabime += 1

    assert gabime == 0, f"{gabime} zgjidhje nuk përputhen"
    print("\nTë gjitha zgjidhjet janë të vlefshme dhe përputhen me README.")


if __name__ == "__main__":
    main()
