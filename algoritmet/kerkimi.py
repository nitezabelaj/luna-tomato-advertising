"""Lakmitar + heqje e anijeve të tepërta -> 34 anije (MSE 0.0443).

Ekzekutimi:  python algoritmet/kerkimi.py
Ruhet:       solutions/kerkimi_x.npy dhe figurat/kerkimi.png
"""
import os
import sys
from pathlib import Path

# dosja kryesore e projektit: skripti punon nga çdo dosje (p.sh. python algoritmet/kerkimi.py)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import matplotlib.pyplot as plt
from esa_code.lta_udp import udp
import kandidatet as kd

plt.switch_backend("Agg")

MAX_ERR = 120              # gabime të lejuara në fund (120/2710 = 0.044)
STOP_ERR = MAX_ERR - 20    # lakmitari ndalon pak më herët; heqja i "shfrytëzon" 20 gabimet e mbetura


def main():
    orb, ph, _, P = kd.gjenero_kandidatet()

    chosen = kd.lakmitar(orb, P, STOP_ERR, verbose=True)
    print("Pas zgjedhjes lakmitare:", len(chosen), "anije")
    mbeten = kd.heqje(P, chosen, MAX_ERR)
    print("Pas heqjes së të tepërtave:", len(mbeten), "anije")

    x = kd.nderto_x(orb, ph, mbeten)
    _, n_ships, mse = udp.fitness(x, postprocess=True)
    dro, lyap, axial = kd.per_familje(x)
    print("Anije:", n_ships, "| MSE:", mse, "| e vlefshme:", mse <= udp.mse_thresh)
    print("DRO:", dro, "| Lyapunov:", lyap, "| Axial:", axial)

    os.makedirs("solutions", exist_ok=True)
    np.save("solutions/kerkimi_x.npy", x)

    A = udp._build_occultation_matrix(*udp._decode_chromosome(x))
    rec = np.clip(A @ np.ones(A.shape[1]), 0, 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    a1.plot(kd.T, udp.target_signal)
    a1.set_title("Sinjali i synuar")
    a2.plot(kd.T, rec)
    a2.set_title(f"I rindërtuar | anije {n_ships} | MSE {mse:.4f}")
    plt.tight_layout()
    plt.savefig("figurat/kerkimi.png", dpi=120)
    print("U ruajt figurat/kerkimi.png dhe solutions/kerkimi_x.npy")


if __name__ == "__main__":
    main()
