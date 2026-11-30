"""Question 4 figure: one closed-loop flight of the cascade controller (storm condition) with every
receding-horizon plan, the flown path, the tracking error and the throttle; plus B2 summary bars.

Usage (from the starter-kit root):  python scripts/phase2_figure.py [seed] [out_dir]
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lander.env import FuelLander                        # noqa: E402
from lander.controllers import CascadeController         # noqa: E402
from lander.wind import engine_powers                    # noqa: E402
from lander import style                                 # noqa: E402
from lander.style import C, SERIES                       # noqa: E402

style.apply()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_print, default_out  # noqa: E402
apply_print()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 5007
OUT = sys.argv[2] if len(sys.argv) > 2 else default_out(ROOT)

os.makedirs(OUT, exist_ok=True)

env = FuelLander("storm")
obs, info = env.reset(seed=seed)
spec = env.scenario.public_dict()
ctl = CascadeController(gravity=spec["gravity"], spec=spec)
ctl.reset()
plans, traj, thr, phase, err = [], [], [], [], []
last = None
for k in range(1000):
    a = ctl.act(obs, info)
    if ctl.plan is not None and ctl.plan is not last:
        plans.append((k / 50, ctl.plan["p"].copy(), ctl.plan["tgo"]))
        last = ctl.plan
    traj.append(info["state"].copy()); thr.append(engine_powers(a)[0]); phase.append(ctl.phase)
    if ctl.phase == "POWERED" and ctl.plan is not None:
        _, pr, vr, _ = ctl._reference(np.r_[info["state"]])
        err.append((k / 50, *(pr - info["state"][:2])))
    obs, r, term, trunc, info = env.step(a)
    if term or trunc:
        break
traj = np.array(traj); t = np.arange(len(traj)) / 50; err = np.array(err)
print("outcome", info["outcome"], "fuel", env.fuel, "n plans", len(plans))

fig, ax = plt.subplots(1, 3, figsize=(6.2, 1.6), gridspec_kw=dict(width_ratios=[0.9, 1, 1]))
cm = plt.get_cmap("viridis")
for i, (t0, p, tg) in enumerate(plans):
    ax[0].plot(p[:, 0], p[:, 1], "-", color=cm(i / max(1, len(plans) - 1)), lw=0.8, alpha=0.8)
ax[0].plot(traj[:, 0], traj[:, 1], "-", color=C["red"], lw=1.6, label="flown")
ax[0].plot([], [], "-", color=cm(0.5), lw=0.8, label=f"{len(plans)} plans")
ax[0].plot([-2, 2], [-0.6, -0.6], color=C["aqua"], lw=4, solid_capstyle="butt")
ax[0].plot(0, ctl.y_gate, "s", color=C["ink"], ms=4, label="gate")
ax[0].set_xlabel("$x$ [m]"); ax[0].set_ylabel("$y$ [m]"); ax[0].legend(fontsize=7, loc="lower left", borderaxespad=0.1, handlelength=1.2)
ax[0].set_title(f"storm, seed {seed}: plans vs flight")
ax[1].plot(err[:, 0], err[:, 1], color=C["blue"], label=r"$x_{ref}-x$")
ax[1].plot(err[:, 0], err[:, 2], color=C["orange"], label=r"$y_{ref}-y$")
for t0, _, _ in plans:
    ax[1].axvline(t0, color=C["grid"], lw=0.8, zorder=0)
ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("tracking error [m]"); ax[1].legend(fontsize=7, loc="lower left", ncol=2, handlelength=1.2)
ax[1].set_title("PD tracking error (grey: replans)")
ax[2].plot(t, thr, color=C["blue"], lw=0.8, label="main throttle $p$")
ax[2].plot(t, np.degrees(traj[:, 4]) / 30, color=C["aqua"], lw=0.8, label=r"tilt $\theta$ / 30$^\circ$")
iT = [i for i, ph in enumerate(phase) if ph == "TERMINAL"]
if iT:
    ax[2].axvspan(t[iT[0]], t[-1], color=C["yellow"], alpha=0.15, label="terminal descent")
ax[2].set_xlabel("$t$ [s]"); ax[2].legend(fontsize=7, loc="upper left", borderaxespad=0.1, handlelength=1.2); ax[2].set_ylim(-1.1, 3.6); ax[2].set_title("actuation")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q4_cascade_storm.pdf"))
