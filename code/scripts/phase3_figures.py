"""Question 5 figures: (1) overview of the ten scenarios with flown trajectories, (2) calibration of the
tracking-error tube, (3) failure analysis of one episode.

Usage (from the starter-kit root):  python scripts/phase3_figures.py [failure_sid] [failure_seed] [out_dir]
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "submissions"))
from lander.env import FuelLander                 # noqa: E402
from lander.scenarios import SCENARIOS            # noqa: E402
from lander.plot import draw_map                  # noqa: E402
from lander import style                          # noqa: E402
from lander.style import C                        # noqa: E402
import submission as SUB                          # noqa: E402

style.apply()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_print, default_out  # noqa: E402
apply_print()
FSID = sys.argv[1] if len(sys.argv) > 1 else "S02"
FSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 292
OUT = sys.argv[3] if len(sys.argv) > 3 else default_out(ROOT)
os.makedirs(OUT, exist_ok=True)
OUTC = {"success": C["blue"], "hazard": C["red"], "off_pad": C["yellow"]}


def fly(sid, seed, **kw):
    env = FuelLander(sid)
    pol = SUB.make_policy(SCENARIOS[sid].public_dict(), **kw)
    obs, info = env.reset(seed=seed); pol.reset()
    traj, plans, last = [], [], None
    for k in range(1000):
        a = pol.act(obs, info)
        if pol.plan is not None and pol.plan is not last:
            plans.append((k - pol.k_since + 1, pol.plan)); last = pol.plan
        traj.append(np.r_[info["state"], float(pol.phase == "TERMINAL")])
        obs, r, te, tr, info = env.step(a)
        if te or tr:
            break
    return np.array(traj), plans, pol, info["outcome"]


# ------------------------------------------------------------------ (1) overview (optional 4th argument "overview")
def overview():
    fig, axs = plt.subplots(2, 5, figsize=(14, 5.0))
    for ax, sid in zip(axs.ravel(), SCENARIOS):
        sc = SCENARIOS[sid]
        draw_map(ax, sc, frame="pad", label=False)
        pol = None
        for seed in range(300, 306):
            traj, plans, pol, outc = fly(sid, seed)
            ax.plot(traj[:, 0], traj[:, 1], color=OUTC.get(outc, C["ink"]), lw=0.9, alpha=0.9)
            ax.plot(traj[0, 0], traj[0, 1], "o", color=C["ink2"], ms=2)
        for P_ in pol.obs:
            ax.add_patch(Polygon(P_, closed=True, fill=False, ec=C["ink2"], lw=0.4, ls="--"))
        ax.plot(pol.path[:, 0], pol.path[:, 1], ":", color=C["ink"], lw=0.8)
        ax.set_title(f"{sid} {sc.name}", fontsize=8); ax.tick_params(labelsize=7)
        ax.set_ylim(-1.2, 11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "q5_overview.pdf"))
    plt.close(fig)



if len(sys.argv) > 4 and sys.argv[4] == "overview":
    overview()

# ------------------------------------------------------------------ (2) calibration of the tube
cal = json.load(open(os.path.join(ROOT, "results", "calibration.json")))
from scipy.stats import norm
z = norm.ppf(0.975)  # 95% quantile of |Gaussian error| (two-sided)
z_one = norm.ppf(0.95)  # actual one-sided constraint tightening
fig, axs = plt.subplots(1, 4, figsize=(6.7, 1.75))
for ax, sid in zip(axs, ["S01", "S03", "S05", "S09"]):
    d = cal[sid]; L = np.array(d["lags"])
    w = SCENARIOS[sid].wind
    kf = SUB.KalmanGust(SCENARIOS[sid].public_dict())
    m06 = z * SUB.tracking_error_std(2.0, 3.0, w.gust_std, w.gust_tau, -np.sqrt(kf.P_ss), L, 0.6 + 2 * w.torque_std)
    m14 = z * SUB.tracking_error_std(2.0, 3.0, w.gust_std, w.gust_tau, -np.sqrt(kf.P_ss), L, 1.4 + 2 * w.torque_std)
    tube = (z_one / z) * np.where(L <= 0.6, m14, np.interp(0.6, L, m14))
    ax.plot(L, d["qx"], "o", color=C["ink"], ms=3, label="empirical 95% quantile $|e_x|$")
    ax.plot(L, m06, "--", color=C["orange"], lw=1, label="model $1.96\\sigma$, $q=0.6$ (uncalibrated)")
    ax.plot(L, m14, "-", color=C["blue"], lw=1.2, label="model $1.96\\sigma$, $q=1.4$ (calibrated)")
    ax.plot(L, tube, "-", color=C["aqua"], lw=2.2, alpha=0.6, label="tightening used, $1.645\\sigma$ (one-sided)")
    ax.axvline(0.5, color=C["grid"], lw=1, zorder=0)
    ax.set_xlim(0, 0.65); ax.set_ylim(0, 0.75)
    ax.set_title(f"{sid}: $\\sigma_\\xi$={w.gust_std}, $\\tau$={w.gust_tau}", fontsize=8)
    ax.set_xlabel("time since replan $t$ [s]")
axs[0].set_ylabel("lateral deviation [m]")
axs[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q5_calibration.pdf"))
plt.close(fig)

# ------------------------------------------------------------------ (3) failure analysis
def fly_full(sid, seed, **kw):
    env = FuelLander(sid)
    pol = SUB.make_policy(SCENARIOS[sid].public_dict(), **kw)
    obs, info = env.reset(seed=seed); pol.reset()
    rows, plans, last = [], [], None
    for k in range(1000):
        a = pol.act(obs, info)
        if pol.plan is not None and pol.plan is not last:
            plans.append((k - pol.k_since + 1, pol.plan)); last = pol.plan
        thr = 0.0 if a[0] <= 0 else (min(a[0], 1.0) + 1) / 2
        rows.append(np.r_[info["state"], float(pol.phase == "TERMINAL"), thr, env.wind_now])
        obs, r, te, tr, info = env.step(a)
        if te or tr:
            break
    return np.array(rows), plans, pol, info


traj, plans, pol, info = fly_full(FSID, FSEED)
outc = info["outcome"]
print("failure episode", FSID, FSEED, outc, "steps", len(traj), "touch", info["touch"])
sc = SCENARIOS[FSID]
t = np.arange(len(traj)) / 50
kT = int(np.argmax(traj[:, 7] > 0.5)) if np.any(traj[:, 7] > 0.5) else len(traj)
fig, axs = plt.subplots(1, 3, figsize=(6.7, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
ax = axs[0]
draw_map(ax, sc, frame="pad", label=False)
for P_ in pol.obs:
    ax.add_patch(Polygon(P_, closed=True, fill=False, ec=C["ink2"], lw=0.5, ls="--"))
cm = plt.get_cmap("viridis")
for i, (k0, P) in enumerate(plans):
    ax.plot(P["p"][:, 0], P["p"][:, 1], "-", color=cm(i / max(1, len(plans) - 1)), lw=0.6)
ax.plot(traj[:kT, 0], traj[:kT, 1], "-", color=C["red"], lw=1.4, label="flown (powered)")
ax.plot(traj[kT:, 0], traj[kT:, 1], "-", color=C["orange"], lw=1.6, label="flown (touchdown law)")
for j in range(kT - 50, len(traj), 15):
    if j < 0:
        continue
    x, y = traj[j, 0], traj[j, 1]
    ax.add_patch(Rectangle((x - 1.0, y - 1.15), 2.0, 2.3, fill=False, ec=C["red"], lw=0.3, alpha=0.4))
kc = len(traj) - 1
if info["touch"] is not None:
    kc = int(np.argmin(np.abs(traj[:, 1] - 0.05) + 10 * (np.arange(len(traj)) < kT)))
x, y, th = traj[kc, 0], traj[kc, 1], traj[kc, 4]
body = np.array([[-0.47, 0.4], [0.47, 0.4], [0.57, -0.33], [-0.57, -0.33]])
legs = np.array([[-0.67, 0.0], [-1.0, -0.9], [0.67, 0.0], [1.0, -0.9]])
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
ax.add_patch(Polygon(body @ R.T + [x, y], closed=True, fc=C["violet"], ec=C["ink"], lw=0.6))
for a_, b_ in [(0, 1), (2, 3)]:
    pp = legs[[a_, b_]] @ R.T + [x, y]
    ax.plot(pp[:, 0], pp[:, 1], color=C["ink"], lw=1.2)
ax.set_xlim(-3.6, 3.6); ax.set_ylim(-1.0, 7.5)
ax.plot([], [], color=cm(0.5), lw=0.8, label=f"{len(plans)} SOCP plans")
ax.legend(fontsize=5.5, loc="upper right", borderaxespad=0.1, handlelength=1.0, framealpha=0.9)
ax.set_title(f"{FSID} seed {FSEED}: {outc}", fontsize=8)
ax2 = axs[1]
ax2.axvspan(t[kT] if kT < len(t) else t[-1], t[-1], color=C["grid"], alpha=0.5, lw=0)
ax2.plot(t, traj[:, 0], color=C["blue"], lw=1.1, label="$x$ [m]")
ax2.plot(t, traj[:, 2], color=C["red"], lw=1.1, label="$v_x$ [m/s]")
ax2.plot(t, traj[:, 9], color=C["ink2"], lw=0.8, ls="--", label="wind $w$ [m/s$^2$]")
ax2.axhline(0, color=C["ink2"], lw=0.6)
ax2.set_xlim(max(0, t[kT] - 1.5), t[min(kc + 25, len(t) - 1)]); ax2.set_ylim(-2.5, 2.2)
ax2.set_xlabel("$t$ [s]"); ax2.legend(fontsize=6.5, loc="lower left", borderaxespad=0.1, handlelength=1.2)
ax2.set_title("lateral motion (grey: touchdown law)", fontsize=8.5)
ax3 = axs[2]
ax3.axvspan(t[kT] if kT < len(t) else t[-1], t[-1], color=C["grid"], alpha=0.5, lw=0)
ax3.plot(t, np.degrees(traj[:, 4]), color=C["violet"], lw=1.1, label=r"tilt $\theta$ [$^\circ$]")
ax3.plot(t, 10 * traj[:, 8], color=C["orange"], lw=0.9, label="throttle $\\times 10$")
ax3.plot(t, 10 * traj[:, 3], color=C["aqua"], lw=0.9, label="$v_y\\times10$ [m/s]")
ax3.axhline(0, color=C["ink2"], lw=0.6)
ax3.set_xlim(*ax2.get_xlim()); ax3.set_ylim(-40, 30)
ax3.set_xlabel("$t$ [s]"); ax3.legend(fontsize=6.5, loc="lower left", borderaxespad=0.1, handlelength=1.2)
ax3.set_title("attitude and thrust", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q5_failure.pdf"))
np.save(os.path.join(ROOT, "results", "failure_traj.npy"), traj)
print("terminal starts at t=%.2f, y=%.2f, theta=%.1f deg, vx=%.2f; touch vx=%.2f x=%.2f" % (
    t[kT], traj[kT, 1], np.degrees(traj[kT, 4]), traj[kT, 2], info["touch"]["vx"], info["touch"]["x"]))
