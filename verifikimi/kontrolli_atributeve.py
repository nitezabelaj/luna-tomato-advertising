"""Krahason atributet e UDP-së me vlerat e përshkrimit të sfidës (ESA SpOC 4, Challenge 3)."""
import os
import sys
from pathlib import Path

# dosja kryesore e projektit: skripti punon nga çdo dosje (p.sh. python algoritmet/kerkimi.py)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
from esa_code.lta_udp import udp

print("message:", repr(udp.message))
print("synodic_period:", round(udp.synodic_period, 4))
print("width:", round(udp.width, 4))
print("dot/width:", round(udp.dot / udp.width, 4))
print("dash/width:", round(udp.dash / udp.width, 4))
print("gap/width:", round(udp.gap / udp.width, 4))
print("letter_gap/width:", round(udp.letter_gap / udp.width, 4))
print("word_gap/width:", round(udp.word_gap / udp.width, 4))
print("num_dro:", udp.num_dro, "| num_lyap:", udp.num_lyap, "| num_axial:", udp.num_axial)
print("max_per_orbit:", udp.max_per_orbit)
print("rreshta db_dro / db_lyap / db_axial:", len(udp.db_dro), len(udp.db_lyap), len(udp.db_axial))
print("mostra te t:", len(udp.t))

t, s = udp.morse_to_signal(udp.message)
print("morse_string:", udp.message_to_morse_string(udp.message))
print("target: mostra", len(t), "| pika 1:", int((s > 0.5).sum()))

print()
for emri, db in (("DRO", udp.db_dro), ("Lyapunov", udp.db_lyap), ("Axial", udp.db_axial)):
    period_days = db[:, 6] / (2.0 * np.pi) * udp.synodic_period
    print(f"{emri}: periudha (ditë) min {period_days.min():.2f} | mediane {np.median(period_days):.2f} "
          f"| max {period_days.max():.2f}")

# kontrollet: dështon me AssertionError nëse ndonjë vlerë nuk përputhet me përshkrimin
assert udp.message == " Tomatoes for sale "
assert abs(udp.synodic_period - 27.8511) < 1e-3
assert abs(udp.width - 0.1036) < 1e-3
assert (udp.num_dro, udp.num_lyap, udp.num_axial) == (188, 291, 300)
assert udp.max_per_orbit == 5
assert len(udp.t) == 2710 and int((udp.target_signal > 0.5).sum()) == 1260
print("\nTë gjitha atributet përputhen me përshkrimin e ESA-s.")
