"""Phase 1 (Questions 3.1-3.3): all figures and numbers of the report.

Usage (from the starter-kit root):  python scripts/phase1_results.py [out_dir]
Writes the figures (PDF) and results_phase1.json into out_dir (default: ../report/figures).
"""
import json, os, sys, time
import numpy as np
import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lander.params import P                                     # noqa: E402
from lander.lcvx import (LanderSOCP, solve_min_fuel, solve_min_landing_error, is_lossless,  # noqa: E402
                         tgo_bounds)
from lander.pointmass import simulate, run_b1, B1_CASES, B1_UNREACHABLE, glide_violation  # noqa: E402
from lander.nonconvex import nonconvex_baseline                 # noqa: E402
from lander import style                                        # noqa: E402
from lander.style import C                                      # noqa: E402

style.apply()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_print, default_out  # noqa: E402
apply_print()
OUT = sys.argv[1] if len(sys.argv) > 1 else default_out(ROOT)
os.makedirs(OUT, exist_ok=True)
R = {}
TG = np.tan(np.radians(45.0))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def cone(ax, xN=0.0, ymax=11):
    xs = np.linspace(-ymax, ymax, 3)
    ax.fill_between(xs + xN, np.abs(xs) * TG, ymax, color=C["aqua"], alpha=0.08, lw=0)
    ax.plot(xs + xN, np.abs(xs) * TG, color=C["aqua"], lw=1, ls="--", label=r"cone $45^\circ$")


def sim_real_engine(sol, g=-10.0, n_sub=40):
    """Point-mass flight of a plan with a REAL engine: it can only deliver rho1 <= ||T|| <= rho2. A commanded
    thrust below rho1 is delivered at rho1 along the same direction (what the engine at 50 % would do)."""
    N = len(sol.u); h = sol.tgo / N / n_sub
    x = np.r_[sol.p[0], sol.v[0], np.exp(sol.z[0])]
    gv = np.array([0.0, g])

    def f(x, k):
        T = sol.u[k] * x[4]
        n = np.linalg.norm(T)
        if n < P.rho1:
            T = T * P.rho1 / n
        return np.r_[x[2:4], T / x[4] + gv, -P.alpha * np.linalg.norm(T)]
    traj = [x.copy()]
    for k in range(N):
        for _ in range(n_sub):
            k1 = f(x, k); k2 = f(x + 0.5 * h * k1, k); k3 = f(x + 0.5 * h * k2, k); k4 = f(x + h * k3, k)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            traj.append(x.copy())
    return np.array(traj)


# =============================================================== Question 3.1, Case A
xA = np.array([-6.0, 10.0, -2.0, -1.0])
prob = LanderSOCP(P, N=40)
assert prob.prob.is_dcp(dpp=True)
# DPP timing: first solve (compilation + solve) vs later solves vs rebuilding the problem every time
t0 = time.perf_counter(); prob.solve(xA, 3.0); t_first = time.perf_counter() - t0
ts = []
for tf in np.linspace(3.0, 6.0, 20):
    t0 = time.perf_counter(); prob.solve(xA, tf); ts.append(time.perf_counter() - t0)
tr = []
for tf in np.linspace(3.0, 6.0, 5):
    t0 = time.perf_counter(); q = LanderSOCP(P, N=40); q.solve(xA, tf); tr.append(time.perf_counter() - t0)
R["dpp"] = dict(first_ms=1e3 * t_first, later_ms=1e3 * float(np.median(ts)), rebuild_ms=1e3 * float(np.median(tr)))

t0 = time.perf_counter()
solA, evA = solve_min_fuel(prob, xA)
t_searchA = time.perf_counter() - t0
gapA = solA.relaxation_gap
R["caseA"] = dict(tf=solA.tgo, fuel_kg=solA.fuel, fuel_s=solA.fuel_s, certified=is_lossless(solA),
                  max_gap=float(gapA.max()), max_rel_gap=float(np.max(gapA / solA.sigma)),
                  n_solves=len(evA), search_s=t_searchA, bounds=tgo_bounds(P, xA))

T = solA.thrust
Tn = np.linalg.norm(T, axis=1)
tk = solA.t[:-1]
fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.0), gridspec_kw=dict(width_ratios=[1.45, 1, 1]))
cone(ax[0])
ax[0].plot(solA.p[:, 0], solA.p[:, 1], "-o", color=C["blue"], ms=2.0, label="nodes")
step = 3
ax[0].quiver(solA.p[:-1:step, 0], solA.p[:-1:step, 1], T[::step, 0], T[::step, 1], color=C["orange"],
             angles="xy", scale_units="xy", scale=40, width=0.006, label="thrust $T_k$")
ax[0].plot(0, 0, "*", color=C["green"], ms=10)
ax[0].set_xlim(-8.5, 4.5); ax[0].set_ylim(-0.5, 11); ax[0].set_aspect("equal")
ax[0].set_xlabel("$x$ [m]"); ax[0].set_ylabel("$y$ [m]"); ax[0].legend(loc="upper right", fontsize=7, handlelength=1.2, borderaxespad=0.1)
ax[0].set_title("Case A: optimal trajectory")
ax[1].step(np.r_[tk, solA.tgo], np.r_[Tn, Tn[-1]], where="post", color=C["blue"], label=r"$\|T_k\|$")
ax[1].step(np.r_[tk, solA.tgo], np.r_[solA.sigma * np.exp(solA.z[:-1]), solA.sigma[-1] * np.exp(solA.z[-2])],
           where="post", color=C["orange"], ls=":", label=r"$\Gamma_k=m_k\sigma_k$")
ax[1].axhline(P.rho1, color=C["ink2"], ls="--", lw=1); ax[1].axhline(P.rho2, color=C["ink2"], ls="--", lw=1)
ax[1].text(0.05, P.rho1 + 1.5, r"$\rho_1$", fontsize=8); ax[1].text(0.05, P.rho2 - 6, r"$\rho_2$", fontsize=8)
ax[1].set_ylim(35, 95); ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("thrust [N]"); ax[1].legend(fontsize=7, loc="center right")
ax[1].set_title("thrust magnitude (bang-bang)")
ax[2].semilogy(tk, np.maximum(gapA, 1e-12), "o-", color=C["violet"], ms=2.5)
ax[2].axhline(1e-4 * solA.sigma.min(), color=C["red"], ls="--", lw=1, label=r"$10^{-4}\min_k\sigma_k$ (sufficient test)")
ax[2].set_xlabel("$t$ [s]"); ax[2].set_ylabel(r"$\sigma_k-\|u_k\|$ [m/s$^2$]"); ax[2].legend(fontsize=7)
ax[2].set_title("nodal relaxation gap")
fig.tight_layout(); save(fig, "q31_caseA.pdf")

# phases of the bang-bang profile
on_max = Tn > 0.99 * P.rho2; on_min = Tn < 1.01 * P.rho1
R["caseA"]["profile"] = dict(n_max=int(on_max.sum()), n_min=int(on_min.sum()),
                             n_mid=int((~on_max & ~on_min).sum()),
                             tilt_deg=np.degrees(np.arctan2(-T[:, 0], T[:, 1])).round(1).tolist(),
                             Tn=Tn.round(2).tolist())

# fuel as a function of tf over the whole feasible range (certified vs uncertified)
tlo, thi = tgo_bounds(P, xA)
grid = np.r_[np.linspace(2.6, 3.4, 41), np.linspace(3.4, thi, 60)]
fu, cert, feas = [], [], []
for tf in grid:
    s = prob.solve(xA, tf)
    feas.append(s is not None)
    fu.append(s.fuel if s is not None else np.nan)
    cert.append(bool(s is not None and is_lossless(s)))
fu, cert, feas = np.array(fu), np.array(cert), np.array(feas)
R["caseA"]["tf_feasible_min"] = float(grid[feas].min()); R["caseA"]["tf_feasible_max"] = float(grid[feas].max())
R["caseA"]["tf_uncert"] = [float(t) for t in grid[feas & ~cert]]
fig, ax = plt.subplots(1, 2, figsize=(4.7, 1.65))
for a, sl in zip(ax, [slice(None), grid <= 3.6]):
    g_, f_, c_ = grid[sl], fu[sl], cert[sl]
    a.plot(g_, 1e3 * f_, "-", color=C["blue"], lw=1.2)
    a.plot(g_[c_], 1e3 * f_[c_], "o", color=C["blue"], ms=2.5, label="certified (lossless)")
    a.plot(g_[~c_ & np.isfinite(f_)], 1e3 * f_[~c_ & np.isfinite(f_)], "x", color=C["red"], ms=4, label="not certified")
    a.plot(solA.tgo, 1e3 * solA.fuel, "*", color=C["orange"], ms=10, label=f"optimum $t_f^*={solA.tgo:.2f}$ s")
    a.set_xlabel("$t_f$ [s]"); a.set_ylabel("fuel [g]")
ax[0].axvline(thi, color=C["ink2"], ls="--", lw=1); ax[0].text(thi - 4.2, 200, r"$t_{\max}$ (Q2.2)", fontsize=7)
ax[0].set_title("fuel vs time of flight (whole feasible range)"); ax[1].set_title("zoom near the minimum")
ax[1].legend(fontsize=7)
fig.tight_layout(); save(fig, "q31_fuel_tf.pdf")

# open-loop simulation in the two actuation modes
R["caseA"]["sim"] = {}
for mode in ["accel", "thrust"]:
    sm = simulate(solA, P, -10.0, mode=mode)
    R["caseA"]["sim"][mode] = dict(pos_err=sm["final_pos_err"], vel_err=sm["final_vel_err"], fuel=sm["fuel"],
                                   x_final=sm["x_final"].tolist(), viol_T=sm["thrust_violation"])

# nonconvex SLSQP baseline vs the SOCP at N = 20, tf = tf*
tf_star = solA.tgo
t0 = time.perf_counter(); runs = nonconvex_baseline(xA, tf_star, N=20, n_starts=12, seed=0); t_nc = time.perf_counter() - t0
p20 = LanderSOCP(P, N=20)
p20.solve(xA, tf_star)                                          # compile once
tt = []
for _ in range(12):
    t0 = time.perf_counter(); s20 = p20.solve(xA, tf_star); tt.append(time.perf_counter() - t0)
sim20 = simulate(s20, P, mode="thrust")
fuels_nc = np.array([r["fuel"] for r in runs])
fe = np.array([r["feasible"] for r in runs]); cv = np.array([r["converged"] for r in runs])
R["nonconvex"] = dict(tf=tf_star, runs=runs, n_conv=int(cv.sum()), n_feas=int(fe.sum()),
                      fuel_best=float(fuels_nc[fe].min()) if fe.any() else None,
                      fuel_median_feas=float(np.median(fuels_nc[fe])) if fe.any() else None,
                      fuel_worst_feas=float(fuels_nc[fe].max()) if fe.any() else None,
                      time_mean=float(np.mean([r["time"] for r in runs])),
                      time_max=float(np.max([r["time"] for r in runs])), time_total=t_nc,
                      socp_fuel=s20.fuel, socp_certified=is_lossless(s20), socp_ms=1e3 * float(np.median(tt)),
                      socp_fuel_thrustmode=sim20["fuel"])

# =============================================================== Question 3.2, Case B
xB, mB = np.array([-6.0, 9.0, -6.0, 0.0]), P.m_dry + 0.17
sB, evB0 = solve_min_fuel(prob, xB, mB)
sB_nc, _ = solve_min_fuel(prob, xB, mB, certify=False)
nfeasB = 0
for tf in np.linspace(*tgo_bounds(P, xB, mB), 200):
    nfeasB += prob.solve(xB, tf, mB) is not None
t0 = time.perf_counter()
solB, dB, evB = solve_min_landing_error(P, xB, mB)
tB = time.perf_counter() - t0
simB = simulate(solB, P)
R["caseB"] = dict(min_fuel_found=sB is not None, min_fuel_found_uncert=sB_nc is not None, n_feasible_of_200=nfeasB,
                  d_star=dB, tf=solB.tgo, fuel_kg=solB.fuel, fuel_s=solB.fuel_s, fuel_available=0.17,
                  xN=solB.p[-1].tolist(), certified=is_lossless(solB), time_s=tB,
                  sim_x_final=simB["x_final"].tolist(), sim_vel_err=simB["final_vel_err"])
fig, ax = plt.subplots(1, 2, figsize=(4.7, 1.7))
cone(ax[0], solB.p[-1, 0], 10)
ax[0].plot(solB.p[:, 0], solB.p[:, 1], "-o", color=C["blue"], ms=2.5, label="two-stage solution")
TB = solB.thrust
ax[0].quiver(solB.p[:-1:3, 0], solB.p[:-1:3, 1], TB[::3, 0], TB[::3, 1], color=C["orange"], angles="xy",
             scale_units="xy", scale=25, width=0.005)
ax[0].plot(0, 0, "*", color=C["green"], ms=10, label="pad centre")
ax[0].annotate("", xy=(solB.p[-1, 0], -0.3), xytext=(0, -0.3), arrowprops=dict(arrowstyle="<->", color=C["red"]))
ax[0].text(solB.p[-1, 0] / 2 - 0.6, -1.1, f"$d^*={dB:.2f}$ m", color=C["red"], fontsize=8)
ax[0].set_xlim(-14, 2); ax[0].set_ylim(-1.5, 10); ax[0].set_aspect("equal"); ax[0].legend(fontsize=7.5, loc="lower left")
ax[0].set_xlabel("$x$ [m]"); ax[0].set_ylabel("$y$ [m]"); ax[0].set_title("Case B (0.17 kg of fuel)")
pe = LanderSOCP(P, N=40, mode="error")
sw = np.linspace(3.40, 3.90, 51)
er, ce = [], []
for tf in sw:
    q = pe.solve(xB, tf, mB)
    er.append(q.landing_error if q is not None else np.nan); ce.append(q is not None and is_lossless(q))
er, ce = np.array(er), np.array(ce)
R["caseB"]["stage1_window"] = [float(sw[np.isfinite(er)].min()), float(sw[np.isfinite(er)].max())]
R["caseB"]["stage1_uncert_min"] = float(np.nanmin(er[~ce])) if (~ce & np.isfinite(er)).any() else None
ax[1].plot(sw, er, "-", color=C["blue"], lw=1)
ax[1].plot(sw[ce], er[ce], "o", color=C["blue"], ms=2.5, label="certified")
ax[1].plot(sw[~ce & np.isfinite(er)], er[~ce & np.isfinite(er)], "x", color=C["red"], ms=4, label="not certified")
ax[1].plot(solB.tgo, dB, "*", color=C["orange"], ms=10, label=f"$t_f^*={solB.tgo:.2f}$ s, $d^*={dB:.2f}$ m")
ax[1].set_xlabel("$t_f$ [s]"); ax[1].set_ylabel(r"$\min|x_N|$ [m] (stage 1)"); ax[1].legend(fontsize=7)
ax[1].set_title("stage 1: landing error vs $t_f$")
fig.tight_layout(); save(fig, "q32_caseB.pdf")

# =============================================================== Question 3.3, Benchmark B1
def make_guidance(certify, store):
    """Guidance of Q3.3. Every returned solution is stored, so that all the columns of Table 2 (fuel, violations,
    nodal gap, real-engine miss) are computed on the very solution that run_b1 simulated."""
    pr = LanderSOCP(P, N=40)

    def guidance(x0, m0):
        s, _ = solve_min_fuel(pr, x0, m0, certify=certify)
        if s is None:
            s, _, _ = solve_min_landing_error(P, x0, m0, certify=certify)
        store[(tuple(np.round(x0, 9)), round(float(m0), 9))] = s
        return s
    return guidance


def d_star_fn(x0, m0):
    return solve_min_landing_error(P, x0, m0, certify=True)[1]


R["b1"] = {}
for certify in [False, True]:
    store = {}
    rows = run_b1(make_guidance(certify, store), d_star_fn)
    for r in rows:
        if r.get("ok"):
            c = B1_CASES[r["case"]]
            sol = store[(tuple(np.round(c[:4], 9)), round(float(P.m_dry + c[4]), 9))]
            r["rel_gap"] = float(np.max(sol.relaxation_gap / sol.sigma))
            r["n_lossy_nodes"] = int(np.sum(sol.relaxation_gap / sol.sigma > 1e-4))
            r["tf"] = sol.tgo
            tr = sim_real_engine(sol)
            r["real_engine_pos_err"] = float(np.hypot(tr[-1, 0] - sol.p[-1, 0], tr[-1, 1]))
            r["real_engine_vel_err"] = float(np.linalg.norm(tr[-1, 2:4]))
    R["b1"]["cert" if certify else "nocert"] = rows

# lossy examples flown with the real engine: case 4 (one lossy node at the tilt switch) and the case with the
# largest real-engine landing error (an extended lossy arc)
rows_nc = R["b1"]["nocert"]
ex = max((r for r in rows_nc if r["reachable"]), key=lambda r: r["real_engine_pos_err"])["case"]
pr = LanderSOCP(P, N=40)
R["lossy_example"] = {}
plans = {}
for ci in [4, ex]:
    c = B1_CASES[ci]; x0, m0 = c[:4], P.m_dry + c[4]
    sl, _ = solve_min_fuel(pr, x0, m0, certify=False)
    sc_, _ = solve_min_fuel(pr, x0, m0, certify=True)
    trl = sim_real_engine(sl)
    plans[ci] = (sl, sc_, trl)
    R["lossy_example"][ci] = dict(tf_lossy=sl.tgo, tf_cert=sc_.tgo, fuel_lossy=sl.fuel, fuel_cert=sc_.fuel,
                                  lossy_nodes=np.where(sl.relaxation_gap / sl.sigma > 1e-4)[0].tolist(),
                                  real_final=trl[-1].tolist(), x0=c.tolist())
fig, ax = plt.subplots(1, 3, figsize=(6.4, 1.8), gridspec_kw=dict(width_ratios=[1, 1, 0.75]))
for a, ci in zip(ax[:2], [4, ex]):
    sl, sc_, _ = plans[ci]
    Tl = sl.thrust; Tln = np.linalg.norm(Tl, axis=1); tt = np.r_[sl.t[:-1], sl.tgo]
    a.step(tt, np.r_[Tln, Tln[-1]], where="post", color=C["red"], label=r"$\|T_k\|$")
    a.step(tt, np.r_[Tl[:, 1], Tl[-1, 1]], where="post", color=C["violet"], lw=1, ls="-.", label=r"$T_{y,k}$")
    G = sl.sigma * np.exp(sl.z[:-1])
    a.step(tt, np.r_[G, G[-1]], where="post", color=C["orange"], ls=":", label=r"$\Gamma_k$")
    a.axhline(P.rho1, color=C["ink2"], ls="--", lw=1); a.axhline(P.rho2, color=C["ink2"], ls="--", lw=1)
    a.axhline(P.rho1 * np.cos(np.radians(30)), color=C["ink2"], ls=":", lw=0.8)
    a.text(0.02, P.rho1 * np.cos(np.radians(30)) - 4, r"$\rho_1\cos\theta_{\max}$", fontsize=7)
    for k in R["lossy_example"][ci]["lossy_nodes"]:
        a.axvspan(sl.t[k], sl.t[k + 1], color=C["red"], alpha=0.12, lw=0)
    tilt = np.degrees(np.arctan2(-Tl[:, 0], Tl[:, 1]))
    a2 = a.twinx(); a2.step(tt, np.r_[tilt, tilt[-1]], where="post", color=C["aqua"], lw=1)
    a2.set_ylim(-95, 35); a2.set_ylabel("tilt [deg]", color=C["aqua"], fontsize=8); a2.grid(False)
    a2.spines["right"].set_visible(True)
    a.set_ylim(25, 95); a.set_xlabel("$t$ [s]"); a.set_ylabel("thrust [N]")
    a.set_title(f"B1 case {ci}, certify=False ($t_f$={sl.tgo:.2f} s)")
ax[0].legend(fontsize=7.5, loc="center left")
sl, sc_, trl = plans[ex]
cone(ax[2], 0, 11)
ax[2].plot(sl.p[:, 0], sl.p[:, 1], "o", color=C["red"], ms=2.5, label="uncertified plan (nodes)")
ax[2].plot(trl[:, 0], trl[:, 1], "-", color=C["ink"], lw=1, label=r"flown with real engine ($\|T\|\geq\rho_1$)")
ax[2].plot(trl[-1, 0], trl[-1, 1], "x", color=C["ink"], ms=7)
ax[2].annotate(f"at $t_f$: $y$={trl[-1, 1]:.1f} m,\n$v_y$=+{trl[-1, 3]:.1f} m/s", xy=(trl[-1, 0], trl[-1, 1]), xytext=(0.9, 5.2),
               fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.7))
ax[2].plot(sc_.p[:, 0], sc_.p[:, 1], "-", color=C["blue"], lw=1, label="certified plan")
ax[2].set_xlim(-1.5, 3.5); ax[2].set_ylim(-0.5, 10.5); ax[2].legend(fontsize=7, loc="upper right")
ax[2].set_xlabel("$x$ [m]"); ax[2].set_ylabel("$y$ [m]"); ax[2].set_title(f"case {ex}: flying the lossy plan")
fig.tight_layout(); save(fig, "q33_lossy.pdf")

with open(os.path.join(OUT, "results_phase1.json"), "w") as f:
    json.dump(R, f, indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if k not in ("b1",)}, indent=1, default=float)[:6000])
