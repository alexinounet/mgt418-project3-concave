"""Question 1.1 sketch: the annulus A (nonconvex) and the lifted convex set C (a truncated solid cone)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lander import style            # noqa: E402
from lander.style import C          # noqa: E402

style.apply()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_print, default_out  # noqa: E402
apply_print()
OUT = sys.argv[1] if len(sys.argv) > 1 else default_out(ROOT)
r1, r2 = 1.0, 2.0
fig = plt.figure(figsize=(4.2, 1.6))
ax = fig.add_subplot(1, 2, 1)
ax.add_patch(Wedge((0, 0), r2, 0, 360, width=r2 - r1, fc=C["blue"], alpha=0.25, ec=C["blue"]))
a = np.array([r1 * 0.95, r1 * 0.3]); a = a / np.linalg.norm(a) * 1.4
ax.plot([a[0], -a[0]], [a[1], -a[1]], "--", color=C["red"], lw=1)
ax.plot([a[0], -a[0]], [a[1], -a[1]], "o", color=C["red"], ms=4)
ax.plot(0, 0, "x", color=C["red"], ms=7)
ax.text(-2.3, -2.15, r"$\frac{1}{2}T+\frac{1}{2}(-T)=0\notin\mathcal{A}$", fontsize=7, color=C["red"])
ax.text(a[0] + 0.05, a[1] + 0.1, "$T$", fontsize=8); ax.text(-a[0] - 0.4, -a[1] - 0.25, "$-T$", fontsize=8)
th = np.linspace(np.pi / 2 - np.radians(30), np.pi / 2 + np.radians(30), 50)
ax.plot(2.3 * np.cos(th[[0, -1]]) * [1, 1] * 0 + [0, 2.3 * np.cos(th[0])], [0, 2.3 * np.sin(th[0])], ":", color=C["ink2"], lw=0.8)
ax.plot([0, 2.3 * np.cos(th[-1])], [0, 2.3 * np.sin(th[-1])], ":", color=C["ink2"], lw=0.8)
ax.text(-0.45, 2.15, r"tilt cone $\theta_{\max}$", fontsize=7.5, color=C["ink2"])
ax.set_aspect("equal"); ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.3, 2.5)
ax.set_xlabel("$T_x$"); ax.set_ylabel("$T_y$"); ax.set_title(r"$\mathcal{A}=\{\rho_1\leq\|T\|\leq\rho_2\}$ (nonconvex)", fontsize=8.5)
ax.text(r1 * 0.55, -r1 * 0.95, r"$\rho_1$", fontsize=8); ax.text(r2 * 0.72, -r2 * 0.78, r"$\rho_2$", fontsize=8)

ax = fig.add_subplot(1, 2, 2, projection="3d")
phi = np.linspace(0, 2 * np.pi, 60)
G = np.linspace(r1, r2, 12)
P_, GG = np.meshgrid(phi, G)
ax.plot_surface(GG * np.cos(P_), GG * np.sin(P_), GG, color=C["blue"], alpha=0.35, lw=0)
for g, c in [(r1, C["ink2"]), (r2, C["ink2"])]:
    rr = np.linspace(0, g, 8)
    R_, PP = np.meshgrid(rr, phi)
    ax.plot_surface(R_ * np.cos(PP), R_ * np.sin(PP), g + 0 * R_, color=C["aqua"], alpha=0.25, lw=0)
    ax.plot(g * np.cos(phi), g * np.sin(phi), g, color=C["blue"], lw=1.2)
ax.plot(r1 * np.cos(phi), r1 * np.sin(phi), 0 * phi, color=C["blue"], lw=0.6, ls="--")
ax.plot(r2 * np.cos(phi), r2 * np.sin(phi), 0 * phi, color=C["blue"], lw=0.6, ls="--")
ax.set_xlabel("$T_x$", labelpad=-8); ax.set_ylabel("$T_y$", labelpad=-8); ax.set_zlabel(r"$\Gamma$", labelpad=-8)
ax.tick_params(labelsize=7, pad=-3)
ax.set_title(r"$\mathcal{C}=\{\|T\|\leq\Gamma,\ \rho_1\leq\Gamma\leq\rho_2\}$ (convex)", fontsize=8.5)
ax.view_init(elev=18, azim=-60)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q1_sets.pdf"))
