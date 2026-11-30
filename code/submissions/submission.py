"""Question 5 submission: hazard-aware, wind-aware, chance-constrained LCvx cascade.

Architecture (every layer is model based; the only optimizer is the SOCP of Phase 1):
  1. Geometry (once per scenario): every hazard and every terrain segment is a convex polygon (pad frame);
     each is inflated by the in-flight bounding box of the lander (Minkowski sum with [-R_X, R_X] x [-R_Y, R_Y]),
     so that "box outside polygon" becomes "centre outside inflated polygon".
  2. Initial guess (once per episode): a shortest collision-free path from the start to the approach gate,
     found by A* on an occupancy grid of the inflated polygons and shortened by line-of-sight pruning.
  3. Guidance (every 0.5 s): the LCvx SOCP to the gate with
       - the known mean wind and altitude shear in the dynamics, and the predicted gust xi_hat e^{-t/tau};
       - collision avoidance by sequential convex programming: around a reference trajectory, the exterior
         of the K closest inflated polygons is replaced at each node by the separating half-plane through the
         closest point (convex feasible set); each half-plane holds at nodes k and k+1 (whole chord);
       - chance-constraint tightening: Pr[n^T r_k >= b] >= 1 - eps under a Gaussian tracking-error model,
         i.e. n^T r_k >= b + z_{1-eps} sqrt(n^T Sigma(t_k) n) + m0, with Sigma(t) propagated through the
         closed-loop error dynamics (PD tracking + OU gust prediction error);
       - a trust region around the reference and l1 obstacle slacks that reduce infeasibility without guaranteeing feasibility.
       - a soft map ceiling with a weighted l1 penalty.
  4. Gust estimation: steady-state Kalman filter of the OU gust from the lateral-acceleration residual.
  5. Tracking (50 Hz): PD law + feed-forward of the wind difference (planned wind - estimated wind); the
     throttle is the projection of the commanded acceleration on the actual body axis.
  6. Terminal descent inside the gate column, with wind feed-forward.
The tube radius of the chance constraints is that of ONE replanning period (0.6 s) and its noise intensity
is calibrated on training seeds (scripts/phase3_calibrate.py).
"""
import heapq
import time
import numpy as np
import cvxpy as cp
from scipy.linalg import solve_continuous_lyapunov, expm
from scipy.stats import norm

from team_guidance.controllers import CascadeController
from team_guidance.lcvx import LanderSOCP, is_lossless, golden_section
from team_guidance.wind import GustEstimator, known_wind, engine_powers
from team_guidance.model import DT
from team_guidance.geometry import obstacle_polygons, closest_point_convex
from team_guidance.params import P as PARAMS, R_X, R_Y, LEG_DOWN


# ---------------------------------------------------------------------- geometry helpers
def convex_hull(pts):
    """Monotone chain; returns the hull vertices counter-clockwise."""
    pts = sorted(map(tuple, np.round(np.asarray(pts, float), 9)))
    if len(pts) <= 2:
        return np.array(pts)

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


def inflate(poly, rx, ry):
    """Minkowski sum of a convex polygon with the box [-rx, rx] x [-ry, ry]."""
    P = np.asarray(poly, float)
    corners = np.array([[rx, ry], [-rx, ry], [-rx, -ry], [rx, -ry]])
    return convex_hull((P[:, None, :] + corners[None]).reshape(-1, 2))


def inside(poly, pts, margin=0.0):
    """Boolean mask: points strictly inside the convex polygon grown by `margin`."""
    P = np.asarray(poly, float)
    ok = np.ones(len(pts), bool)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)          # outward normal (CCW polygon)
        ok &= (pts - a) @ n < margin
    return ok


# ---------------------------------------------------------------------- gust estimation (Kalman filter)
class KalmanGust(GustEstimator):
    """Steady-state Kalman filter for the OU gust  xi_{k+1} = phi xi_k + w_k,  Var w = s^2 (1 - phi^2),
    observed through the lateral-acceleration residual  y_k = xi_k + v_k  (Var v = R: random engine dispersion,
    measured once on training seeds, R ~ 1.8^2). Unlike the fixed exponential filter, the gain adapts to the
    scenario: weak, slow gusts are trusted less than strong, fast ones. P_ss is the steady error variance."""
    R_MEAS = 1.8 ** 2

    def __init__(self, spec, params=PARAMS, enabled=True):
        super().__init__(spec, params, enabled=enabled)
        w = spec["wind"]
        sg, tau = w["gust_std"], w["gust_tau"]
        self.phi = np.exp(-DT / tau) if sg > 0 else 0.0
        Q = sg ** 2 * (1 - self.phi ** 2)
        P_ = sg ** 2
        for _ in range(5000):                      # Riccati iteration to steady state
            Pm = self.phi ** 2 * P_ + Q
            K = Pm / (Pm + self.R_MEAS) if Pm > 0 else 0.0
            P_ = (1 - K) * Pm
        self.K, self.P_ss = K, P_

    def update(self, s, a_prev):
        if self.prev_s is not None and self.enabled and self.K > 0:
            ps = self.prev_s
            pm, c = engine_powers(a_prev)
            th, m = ps[4], ps[6]
            a_model = (self.p.F * pm * -np.sin(th) + self.p.F_side * c * np.cos(th)) / m + known_wind(self.wind, ps[1])
            y = (s[2] - ps[2]) / DT - a_model
            xm = self.phi * self.xi_hat
            self.xi_hat = xm + self.K * (y - xm)
        self.prev_s = np.array(s, dtype=float).copy()
        return self.xi_hat


# ---------------------------------------------------------------------- robust margins (chance constraints)
def tracking_error_std(kp, kd, gust_std, gust_tau, est_tau, t, noise_std=0.0):
    """Std of the position tracking error t seconds after a replan, per axis, for the closed loop
         e'' = -kd e' - kp e + d,   d = gust prediction error + white acceleration noise,
    where the prediction error of an OU gust grows from the estimator error (lag est_tau) as
    Var = s0^2 e^{-2t/tau} + gust_std^2 (1 - e^{-2t/tau}). We model d itself as an OU process with std
    gust_std and correlation gust_tau started at the estimator-error std s0, and propagate the covariance
    of x = (e, e', d) with the Lyapunov differential equation (closed form via the matrix exponential)."""
    if gust_std <= 0 and noise_std <= 0:
        return np.zeros_like(np.asarray(t, float))
    lam = 1.0 / gust_tau
    A = np.array([[0, 1, 0], [-kp, -kd, 1], [0, 0, -lam]])
    Q = np.diag([0.0, noise_std ** 2, 2 * lam * gust_std ** 2])
    s0 = gust_std * np.sqrt(est_tau / (est_tau + gust_tau)) if est_tau > 0 else -est_tau   # estimate error std
    S0 = np.diag([0.0, 0.0, s0 ** 2])
    Sinf = solve_continuous_lyapunov(A, -Q)
    out = []
    for tk in np.atleast_1d(t):
        E = expm(A * tk)
        S = Sinf + E @ (S0 - Sinf) @ E.T
        out.append(np.sqrt(max(S[0, 0], 0.0)))
    return np.array(out)


# ---------------------------------------------------------------------- controller
class HazardCascade(CascadeController):
    name = "hazard-aware robust LCvx cascade"

    def __init__(self, spec, hazards=True, robust=True, wind=True, astar=True, K=3, N=20, eps=0.05,
                 m0=0.10, x_tol=0.25, delta=2.0, n_scp=3, kp_trk=(2.0, 2.0), kd_trk=(3.0, 3.0), gamma_deg=0.0,
                 cone_deg=60.0, t_cone=1.5, project=True, kalman=True, tgo_margin=1.25, derate=0.8,
                 ceiling=2.0, noise_q=1.4, t_tube=0.6, term=(1.0, 0.6, 3.0, 1.5), rx=R_X, ry=R_Y,
                 coast=False, longer_tol=0.2, y_gate=None, v_gate=None, theta_plan=25.0, theta_trk=35.0):
        super().__init__(gravity=spec["gravity"], spec=spec, N=N, x_tol=x_tol, kp_trk=kp_trk, kd_trk=kd_trk,
                         tgo_margin=tgo_margin, derate=derate, y_gate=y_gate, v_gate=v_gate, theta_trk_deg=theta_trk)
        self.coast, self.longer_tol = coast, longer_tol
        self.project = project
        self.term = term                 # terminal: (position gain, max lateral speed, velocity gain, max |vx| at entry)
        self.spec, self.use_haz, self.use_rob, self.use_wind, self.use_astar = spec, hazards, robust, wind, astar
        self.K, self.delta, self.n_scp, self.m0 = (K if hazards else 0), delta, n_scp, m0
        w = spec["wind"]
        self.shear = w["shear"] if wind else 0.0
        self.gust = KalmanGust(spec, enabled=wind) if kalman else GustEstimator(spec, enabled=wind)
        c = 0.5 * (spec["pad"][0] + spec["pad"][1])
        # map limits: the episode is "out" above H + 3 m, so the planner may use up to H + ceiling
        lim = ((0.8 - c, 20.0 - 0.8 - c), 400 / 30.0 + ceiling - (spec["pad"][2] + 0.6))
        self.lim = lim
        # With hazards, terrain is an explicit obstacle: the glide slope is replaced by "stay above the gate"
        # (gamma = 0) and a steep final-approach cone over the last t_cone seconds.
        if not hazards:
            gamma_deg, cone_deg = 30.0, None
        self.t_cone = t_cone
        self.G = LanderSOCP(self.p, N, self.g, mode="fuel", terminal="gate", theta_max_deg=theta_plan,
                            gamma_deg=gamma_deg, glide_from=1, thrust_frac=self.derate, y_gate=self.y_gate,
                            v_gate=self.v_gate, x_tol=x_tol, shear=self.shear, n_obs=self.K,
                            trust_region=self.K > 0, map_limits=(lim[0], 1e3), cone_deg=cone_deg)
        # soft ceiling (exact l1 penalty): a hard one makes every short horizon infeasible when the lander is
        # just below it and still climbing, and the planner then "waits" with a long, wasteful horizon
        G = self.G
        self.s_ceil = cp.Variable(N, nonneg=True, name="s_ceil")
        G.prob = cp.Problem(cp.Minimize(G.prob.objective.expr + 1e3 * cp.sum(self.s_ceil)),
                            G.prob.constraints + [G.r[1:, 1] <= lim[1] + self.s_ceil])
        assert G.prob.is_dcp(dpp=True)
        # obstacles in the pad frame, inflated by the lander's in-flight bounding box
        polys, kinds = obstacle_polygons(spec)
        self.obs = []
        for P_, kd_ in zip(polys, kinds):
            P_ = np.asarray(P_, float)
            if kd_ == "ground" and np.all(np.abs(P_[P_[:, 1] > -29, 1] + LEG_DOWN) < 0.05):
                continue                       # flat ground at pad level: below the gate floor y_k >= y_N
            self.obs.append(inflate(P_, rx, ry))
        # chance-constraint tightening: Gaussian tracking-error std after t seconds, per axis
        z = norm.ppf(1 - eps)
        tq = np.linspace(0, 10, 101)
        # white acceleration noise of the error model: engine dispersion + attitude transients (+ torque noise);
        # its intensity noise_q is calibrated on training seeds (scripts/phase3_calibrate.py)
        noise = noise_q + 2.0 * w.get("torque_std", 0.0)
        est = -np.sqrt(self.gust.P_ss) if kalman else 0.4      # (negative = given error std)
        sx = tracking_error_std(self.kp_trk[0], self.kd_trk[0], w["gust_std"], w["gust_tau"], est, tq, noise)
        sy = tracking_error_std(self.kp_trk[1], self.kd_trk[1], 0.0, 1.0, 0.4, tq, noise)
        # tube of ONE replanning period: only the first 0.5 s of a plan is flown before the next replan from the
        # measured state, so the deviation to guard against saturates at its value after t_tube seconds
        sx, sy = np.where(tq <= t_tube, sx, np.interp(t_tube, tq, sx)), np.where(tq <= t_tube, sy, np.interp(t_tube, tq, sy))
        self._tq, self._mx, self._my = tq, z * sx, z * sy
        self.reset()

    # ------------------------------------------------------------------ bookkeeping
    def reset(self):
        super().reset()
        self.xi = 0.0
        if hasattr(self, "gust"):
            self.gust.reset()
        self.a_prev = np.zeros(2)
        self.path = None
        self.log.update(slack=[], plans=[])

    def act(self, obs, info=None):
        s = np.asarray(info["state"], float)
        self.xi = self.gust.update(s, self.a_prev) if self.use_wind else 0.0
        if self.path is None and self.K > 0:
            self.path = self._astar(s[:2]) if self.use_astar else np.array([s[:2], [0.0, self.y_gate]])
        a = super().act(obs, info)
        self.a_prev = np.asarray(a, float)
        return a

    # ------------------------------------------------------------------ wind model
    def _wind_nodes(self, t):
        """Known lateral wind at the nodes without the shear term (which is in the SOCP): mean + shear * l / 10
        + predicted gust xi_hat e^{-t / tau}."""
        if not self.use_wind:
            return np.zeros(len(t))
        w = self.spec["wind"]
        return w["mean"] + w["shear"] * LEG_DOWN / 10.0 + self.xi * np.exp(-np.asarray(t) / w["gust_tau"])

    def _wind_now(self, s):
        if not self.use_wind:
            return 0.0
        return float(known_wind(self.spec["wind"], s[1])) + self.xi

    # ------------------------------------------------------------------ geometric initial guess
    def _astar(self, start, h=0.25, margin=0.25):
        (xlo, xhi), ymax = self.lim
        xs = np.arange(xlo, xhi + 1e-9, h); ys = np.arange(-0.5, ymax + 1e-9, h)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        pts = np.c_[X.ravel(), Y.ravel()]
        occ = np.zeros(len(pts), bool)
        for Pi in self.obs:
            occ |= inside(Pi, pts, margin)
        occ = occ.reshape(X.shape)
        goal = np.array([0.0, self.y_gate])

        def cell(p):
            return (int(np.clip(round((p[0] - xlo) / h), 0, len(xs) - 1)),
                    int(np.clip(round((p[1] + 0.5) / h), 0, len(ys) - 1)))

        def nearest_free(c):
            if not occ[c]:
                return c
            free = np.argwhere(~occ)
            j = np.argmin(np.sum((free - np.array(c)) ** 2, axis=1))
            return tuple(free[j])
        s0, g0 = nearest_free(cell(start)), nearest_free(cell(goal))
        nb = [(i, j, np.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        dist, prev, pq = {s0: 0.0}, {}, [(0.0, s0)]
        while pq:
            _, c = heapq.heappop(pq)
            if c == g0:
                break
            for di, dj, w in nb:
                n = (c[0] + di, c[1] + dj)
                if not (0 <= n[0] < len(xs) and 0 <= n[1] < len(ys)) or occ[n]:
                    continue
                nd = dist[c] + w
                if nd < dist.get(n, np.inf):
                    dist[n], prev[n] = nd, c
                    heapq.heappush(pq, (nd + np.hypot(n[0] - g0[0], n[1] - g0[1]), n))
        if g0 not in dist:
            return np.array([start, goal])
        cells = [g0]
        while cells[-1] != s0:
            cells.append(prev[cells[-1]])
        path = np.array([[xs[i], ys[j]] for i, j in cells[::-1]])
        path[0], path[-1] = start, goal

        def free_seg(a, b):
            n = max(2, int(np.linalg.norm(b - a) / (h / 2)))
            q = a + np.linspace(0, 1, n)[:, None] * (b - a)
            return not any(inside(Pi, q, margin * 0.8).any() for Pi in self.obs)
        out, i = [path[0]], 0                                     # line-of-sight shortcutting
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not free_seg(path[i], path[j]):
                j -= 1
            out.append(path[j]); i = j
        return np.array(out)

    def _path_ref(self, tgo):
        """Reference node positions: the geometric path traversed at constant speed in tgo seconds."""
        P_ = self.path
        seg = np.linalg.norm(np.diff(P_, axis=0), axis=1)
        sc = np.r_[0, np.cumsum(seg)]
        q = np.linspace(0, sc[-1], self.N + 1)
        return np.c_[np.interp(q, sc, P_[:, 0]), np.interp(q, sc, P_[:, 1])]

    def _plan_ref(self, tgo=None):
        """Reference node positions: the remaining part of the current plan, resampled on N + 1 nodes
        (proportionally, so that a longer horizon stretches the same path instead of parking at the gate)."""
        P_ = self.plan
        t_el = self.k_since / 50
        tn = np.linspace(t_el, P_["tgo"], self.N + 1)
        tp = np.arange(self.N + 1) * P_["dt"]
        return np.c_[np.interp(tn, tp, P_["p"][:, 0]), np.interp(tn, tp, P_["p"][:, 1])]

    # ------------------------------------------------------------------ half-planes (SCP linearization)
    def _halfspaces(self, ref, t):
        N, K = self.N, self.K
        H = np.zeros((K, N + 1, 2)); b = np.full((K, N + 1), -1e3)
        mx = np.interp(t, self._tq, self._mx) if self.use_rob else np.zeros(N + 1)
        my = np.interp(t, self._tq, self._my) if self.use_rob else np.zeros(N + 1)
        m0 = self.m0 if self.use_rob else 0.0
        for k in range(1, N + 1):
            cand = []
            for Pi in self.obs:
                q, d, n = closest_point_convex(Pi, ref[k])
                cand.append((d, q, n))
            cand.sort(key=lambda c: c[0])
            for j, (d, q, n) in enumerate(cand[:K]):
                if d > 6.0:
                    break
                marg = m0 + np.hypot(n[0] * mx[k], n[1] * my[k])
                H[j, k], b[j, k] = n, n @ q + marg
        return [(H[j], b[j]) for j in range(K)]

    # ------------------------------------------------------------------ planning
    def _solve(self, s, tgo, certify=True, ref=None):
        self.log["n_solves"] += 1
        t = np.linspace(0, tgo, self.N + 1)
        w = self._wind_nodes(t[:-1])
        kw = {}
        if self.K > 0:
            if ref is None:
                ref = self._path_ref(tgo)
            ref = ref.copy(); ref[0] = s[:2]
            kw = dict(halfspaces=self._halfspaces(ref, t), pbar=ref, delta=self.delta)
        # final-approach cone on the last t_cone seconds, never on the first half of the horizon (the current
        # state may lie outside the cone when the lander is low and off-centre)
        sol = self.G.solve(s[:4], tgo, s[6], wind=w, allow_off=(not self.hover_possible) or self.coast,
                           t_cone=min(self.t_cone, 0.5 * tgo), **kw)
        if sol is None or (certify and not self._lossless(sol, s[6])):
            return None
        wx = w + self.shear / 10.0 * sol.p[:-1, 1]
        return dict(kind="lcvx", tgo=tgo, dt=tgo / self.N, p=sol.p, v=sol.v, a=sol.u, m=np.exp(sol.z), sol=sol,
                    wx=wx, slack=sol.slack, ref=ref)

    def _lossless(self, sol, m):
        if not self.coast:
            return is_lossless(sol, 1e-3)
        # engine-off nodes have sigma ~ 0: an absolute tolerance (fraction of the maximum acceleration)
        return bool(np.max(sol.relaxation_gap) <= 1e-3 * self.p.rho2 / m)

    def _scp(self, s, plan, n_iter, certify):
        """Sequential convex programming at fixed tgo: re-linearize around the last solution."""
        for _ in range(n_iter):
            if plan is None or plan["slack"] < 1e-6 and np.max(np.abs(plan["p"] - plan["ref"])) < 0.05:
                break
            new = self._solve(s, plan["tgo"], certify=certify, ref=plan["p"])
            if new is None:
                break
            plan = new
        return plan

    def _cost(self, plan):
        return np.inf if plan is None else plan["sol"].fuel + 10.0 * plan["slack"]

    def _search(self, s, refine=6):
        plans = {}
        if self.K > 0:
            if self.plan is not None or self.path is None:
                self.path = self._astar(s[:2]) if self.use_astar else np.array([s[:2], [0.0, self.y_gate]])

        def f(t):
            plan = self._solve(s, t, ref=self._path_ref(t) if self.K > 0 else None)
            if plan is not None and self.K > 0:
                plan = self._scp(s, plan, 1, True)
            plans[t] = plan
            return self._cost(plan)

        grid = np.asarray(self.tgo_grid, float)
        vals = np.array([f(t) for t in grid])
        if not np.isfinite(vals).any():
            return None
        i = int(np.argmin(vals))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        golden_section(f, a, b, tol=1e-3, max_iter=refine)
        best = min((p for p in plans.values() if p is not None), key=self._cost)
        longer = self._solve(s, self.tgo_margin * best["tgo"], ref=best["p"] if self.K else None)
        if longer is not None and self.K > 0:
            longer = self._scp(s, longer, self.n_scp, True)
        out = longer if longer is not None and self._cost(longer) < self._cost(best) + self.longer_tol else best
        if self.K > 0:
            out = self._scp(s, out, self.n_scp, True)
        return out

    def _replan(self, s):
        if self.plan is not None:
            tgo = self.plan["tgo"] - self.k_since / 50
            if tgo > 0.6:
                for f in (1.0, 1.15, 1.3):
                    ref = self._plan_ref(f * tgo) if self.K > 0 else None
                    plan = self._solve(s, f * tgo, certify=False, ref=ref)
                    if plan is not None and plan["slack"] < 1e-3:
                        self.log["slack"].append(plan["slack"])
                        return plan
                    if plan is not None and self.K > 0:
                        plan = self._scp(s, plan, 1, False)
                        if plan is not None and plan["slack"] < 1e-3:
                            return plan
        return self._search(s)

    # ------------------------------------------------------------------ tracking
    def _reference(self, s):
        P_ = self.plan
        t = self.k_since / 50
        i = min(int(t / P_["dt"]), self.N - 1)
        tau = min(t - i * P_["dt"], P_["dt"])
        a = P_["a"][i]
        acc = a + np.array([P_["wx"][i], self.g])
        v_ref = P_["v"][i] + tau * acc
        p_ref = P_["p"][i] + tau * P_["v"][i] + 0.5 * tau * tau * acc
        return i, p_ref, v_ref, a

    def _track(self, s):
        i, p_ref, v_ref, a = self._reference(s)
        self.log["track_err"].append(float(np.linalg.norm(p_ref - s[:2])))
        ff = np.array([self.plan["wx"][i] - self._wind_now(s), 0.0])      # planned wind - actual wind
        a_cmd = a + ff + self.kp_trk * (p_ref - s[:2]) + self.kd_trk * (v_ref - s[2:4])
        theta_ff = None
        if (not self.hover_possible or self.coast) and np.linalg.norm(a) < 0.5 * self.a_min(s[6]):
            nxt = [k for k in range(i, self.N) if np.linalg.norm(self.plan["a"][k]) > 1e-3]
            ak = self.plan["a"][nxt[0]] if nxt else np.array([0.0, 1.0])
            theta_ff = np.arctan2(-ak[0], ak[1])
        return self._to_action(s, a_cmd, theta_ff=theta_ff)

    def _go_terminal(self, s):
        """Start the terminal descent only inside the gate column (|x| < 1.0 m, |vx| < 1.5 m/s);
        otherwise keep replanning towards the gate."""
        if not self.hover_possible:                  # cannot hover: the provided gate logic (no waiting)
            return super()._go_terminal(s)
        near = abs(s[0]) < 1.0 and abs(s[2]) < self.term[3]
        short = self.plan is not None and self.plan["tgo"] - self.k_since / 50 < 0.6 and s[1] < 3.0 and near
        return (s[1] < self.y_gate + 0.1 and near) or short or s[1] < self.y_gate - 0.4

    def _throttle(self, s, a_cmd):
        """Hover-capable: thrust = projection of a_cmd on the ACTUAL body axis (no vertical overshoot while the
        attitude is still rotating or saturated); otherwise the provided pulse modulation."""
        if not self.hover_possible or not self.project or self.phase == "TERMINAL":
            return super()._throttle(s, a_cmd)
        d = np.array([-np.sin(s[4]), np.cos(s[4])])
        p = float(max(a_cmd @ d, 0.0) * s[6] / self.p.F)
        if self.coast and p < 0.5:                      # engine-off phases: demand below 50 % flown as pulses
            self.sd_main += p
            if self.sd_main >= 0.5:
                self.sd_main -= 0.5
                return 0.5
            return 0.0
        self.sd_main = 0.0
        return float(np.clip(p, 0.5, 1.0))

    def _terminal(self, s):
        vy = -self.v_gate if abs(s[0]) < 0.5 else -0.4          # slow down the descent while off-centre
        kx, vmax, kv, _ = self.term
        v_ref = np.array([np.clip(-kx * s[0], -vmax, vmax), vy])
        a_cmd = np.array([-self._wind_now(s), -self.g]) + np.array([kv, 3.0]) * (v_ref - s[2:4])
        engine = self.a_min(s[6]) < -self.g or s[3] < -self.v_gate
        return self._to_action(s, a_cmd, engine=engine)

    def _fallback(self, s):
        v_ref = np.array([np.clip(-0.5 * s[0], -1.5, 1.5), -np.clip(0.5 * s[1], 0.6, 3.0)])
        a_cmd = np.array([-self._wind_now(s), -self.g]) + np.array([1.5, 2.0]) * (v_ref - s[2:4])
        engine = self.hover_possible or s[3] < v_ref[1] - 0.3
        return self._to_action(s, a_cmd, engine=engine)


class FastLander(HazardCascade):
    """Fuel-lean variant: engine-off phases in the plan, local re-optimization of the time to go at every
    replan, and a constant-deceleration terminal descent (instead of a constant-velocity one)."""
    name = "fuel-lean hazard-aware LCvx cascade"

    def __init__(self, spec, v_td=1.0, a_term=3.0, y_td=0.1, replan_f=(0.85, 1.0, 1.15), x_off=0.5,
                 vy_off=0.6, kvy=3.0, t_vert=0.0, vx_end=0.3, x_end=0.5, tilt_end=10.0, t_free=0.3,
                 late_every=None, late_t=1.5, replan_every=25, short_y=3.0, short_t=0.6, min_rem=0.6,
                 tgo_grid=None, lead=0.0, term2=False, a_on=4.5, y_c=0.08, cut_one_leg=False, a_frac=0.85,
                 lowg_term2=False, w_alt=0.0, a_safe=None, vx_max=None, x_margin=0.0, budget_ms=None,
                 vy_min=None, drift_ign=None, brake_a=None, v_floor=0.8, solve_rate=0.5, solve_base=60,
                 derate_hi=None, y_corr=None, **kw):
        kw.setdefault("coast", True)
        kw.setdefault("longer_tol", 0.0)
        g = abs(spec["gravity"])
        can_hover = PARAMS.rho1 / PARAMS.m_dry < g
        a_on = min(a_on, a_frac * PARAMS.F / 5.0 - g)       # keep a thrust reserve at the end of the flight
        if can_hover:                       # gate speed on the terminal deceleration profile
            yg = kw.get("y_gate") or 1.0
            kw["y_gate"] = yg
            if term2:
                kw.setdefault("v_gate", float(np.sqrt(v_td ** 2 + 2 * a_on * max(yg - y_c, 0.0))))
            kw.setdefault("v_gate", float(np.sqrt(v_td ** 2 + 2 * a_term * max(yg - y_td, 0.0))))
        elif lowg_term2 and term2:          # low gravity: same late-ignition descent from a lower, faster gate
            yg = kw.get("y_gate") or 1.0
            kw["y_gate"] = yg
            kw.setdefault("v_gate", float(np.sqrt(v_td ** 2 + 2 * a_on * max(yg - y_c, 0.0))))
        self.v_td, self.a_term, self.y_td, self.replan_f = v_td, a_term, y_td, replan_f
        self.x_off, self.vy_off, self.kvy = x_off, vy_off, kvy
        self.t_vert, self.t_free, self.late_every, self.late_t = t_vert, t_free, late_every, late_t
        self.y_corr = y_corr            # below this height (pad frame): the vertical-segment constraints apply
        self.short_y, self.short_t, self.min_rem = short_y, short_t, min_rem
        self.lead = lead
        self.term2, self.a_on, self.y_c, self.cut_one_leg = term2, a_on, y_c, cut_one_leg
        self.lowg_term2 = lowg_term2
        self.a_safe = a_safe
        self.drift_ign = drift_ign
        self.solve_rate, self.solve_base = solve_rate, solve_base
        self.derate_hi = derate_hi
        self.budget_ms = budget_ms                 # compute governor (wall-clock time per step, on this machine)
        self._t_used, self._n_steps, self.economy = 0.0, 0, False
        self.burning = False
        super().__init__(spec, **kw)
        self.replan_every = self.replan_every0 = replan_every
        self.late_every = replan_every if late_every is None else late_every
        extra = []
        if vx_max is not None:          # lateral speed cap (room to brake against gusts)
            extra.append(cp.abs(self.G.v[1:, 0]) <= vx_max)
        self.brake_a, self.v_floor = brake_a, v_floor
        if brake_a is not None:         # lateral speed that can still be braked before the pad axis
            self.vcap = cp.Parameter(self.N, nonneg=True, name="vcap", value=np.full(self.N, 99.0))
            extra.append(cp.abs(self.G.v[1:, 0]) <= self.vcap)
        if vy_min is not None:          # descent-rate cap: the final burn never needs the whole thrust reserve
            extra.append(self.G.v[1:, 1] >= -vy_min)
        if x_margin > 0:                # keep away from the left/right map edges
            (xlo, xhi), _ = self.lim
            extra += [self.G.r[1:, 0] >= xlo + x_margin, self.G.r[1:, 0] <= xhi - x_margin]
        if extra:
            self.G.prob = cp.Problem(self.G.prob.objective, self.G.prob.constraints + extra)
            assert self.G.prob.is_dcp(dpp=True)
        if w_alt > 0:                   # tie-break between equal-fuel plans: no useless climb
            G = self.G
            G.prob = cp.Problem(cp.Minimize(G.prob.objective.expr + w_alt * cp.sum(cp.pos(G.r[1:, 1] - G.x0[1]))),
                                G.prob.constraints)
            assert G.prob.is_dcp(dpp=True)
        if tgo_grid is not None:
            self.tgo_grid = np.asarray(tgo_grid, float)
        if t_vert > 0 or y_corr is not None:   # vertical final segment / low-altitude corridor
            G, N = self.G, self.N
            self.endmask = cp.Parameter(N + 1, nonneg=True, name="endmask", value=np.zeros(N + 1))
            te = np.tan(np.radians(tilt_end))
            extra = [cp.multiply(self.endmask, cp.abs(G.v[:, 0])) <= vx_end,
                     cp.multiply(self.endmask, cp.abs(G.r[:, 0])) <= x_end,
                     cp.multiply(self.endmask[:N], cp.abs(G.u[:, 0]) - te * G.u[:, 1]) <= 0]
            G.prob = cp.Problem(G.prob.objective, G.prob.constraints + extra)
            assert G.prob.is_dcp(dpp=True)

    def _solve(self, s, tgo, certify=True, ref=None):
        if self.t_vert > 0 or self.y_corr is not None:
            t = np.linspace(0, tgo, self.N + 1)
            m = (t >= tgo - self.t_vert) if self.t_vert > 0 else np.zeros(self.N + 1, bool)
            if self.y_corr is not None:
                r_ref = (np.asarray(ref) if ref is not None else
                         np.c_[np.linspace(s[0], 0.0, self.N + 1), np.linspace(s[1], self.y_gate, self.N + 1)])
                m = m | (r_ref[:, 1] < self.y_corr)
            self.endmask.value = (m & (t >= min(self.t_free, 0.5 * tgo))).astype(float)
            return self._solve_inner(s, tgo, certify=certify, ref=ref)
        return self._solve_inner(s, tgo, certify=certify, ref=ref)

    def _solve_inner(self, s, tgo, certify=True, ref=None):
        if self.brake_a is not None:
            if ref is None:
                r_ref = np.c_[np.linspace(s[0], 0.0, self.N + 1), np.linspace(s[1], self.y_gate, self.N + 1)]
            else:
                r_ref = np.asarray(ref)
            cap = self.v_floor + np.sqrt(2 * self.brake_a * np.abs(r_ref[1:, 0]))
            self.vcap.value = np.maximum(cap, abs(s[2]) + 0.05) if False else cap
            # never make the first node infeasible: the current speed is what it is
            self.vcap.value[0] = max(cap[0], abs(s[2]) + 1.0)
        return super()._solve(s, tgo, certify=certify, ref=ref)

    def _track(self, s):
        if self.lead <= 0:
            return super()._track(s)
        i, p_ref, v_ref, a = self._reference(s)
        self.log["track_err"].append(float(np.linalg.norm(p_ref - s[:2])))
        ff = np.array([self.plan["wx"][i] - self._wind_now(s), 0.0])
        fb = self.kp_trk * (p_ref - s[:2]) + self.kd_trk * (v_ref - s[2:4])
        a_cmd = a + ff + fb
        P_ = self.plan
        t = self.k_since / 50 + self.lead                    # attitude look-ahead: the body needs time to rotate
        j = min(int(t / P_["dt"]), self.N - 1)
        a_lead = P_["a"][j] + np.array([P_["wx"][j] - self._wind_now(s), 0.0]) + fb
        theta_ff = np.arctan2(-a_lead[0], a_lead[1]) if np.linalg.norm(a_lead) > 1e-6 else None
        if (not self.hover_possible or self.coast) and np.linalg.norm(a) < 0.5 * self.a_min(s[6]):
            nxt = [k for k in range(i, self.N) if np.linalg.norm(P_["a"][k]) > 1e-3]
            ak = P_["a"][nxt[0]] if nxt else np.array([0.0, 1.0])
            theta_ff = np.arctan2(-ak[0], ak[1])
        return self._to_action(s, a_cmd, theta_ff=theta_ff)

    def _go_terminal(self, s):
        if not self.hover_possible and not (self.lowg_term2 and self.term2):
            return super()._go_terminal(s)
        near = abs(s[0]) < 1.0 and abs(s[2]) < self.term[3]
        short = (self.plan is not None and self.plan["tgo"] - self.k_since / 50 < self.short_t
                 and s[1] < self.short_y and near)
        if self.term2 and self.a_safe is not None and near and s[3] < -self.v_td:
            # safety: the deceleration needed to touch down at v_td is getting close to the thrust reserve
            a_req = (s[3] ** 2 - self.v_td ** 2) / (2 * max(s[1] - self.y_c, 0.05))
            if a_req >= self.a_safe:
                return True
        return (s[1] < self.y_gate + 0.1 and near) or short or s[1] < self.y_gate - 0.4

    def _step(self, s):
        # replan more often near the end of the powered phase
        if self.plan is not None and self.plan["tgo"] - self.k_since / 50 < self.late_t:
            self.replan_every = self.late_every
        else:
            self.replan_every = self.replan_every0
        if self._eco():
            self.replan_every = max(self.replan_every, 20)
        return super()._step(s)

    def _eco(self):
        """Compute economy: deterministic (number of SOCP solves against the number of steps), plus a wall-clock
        emergency brake that only acts on a machine much slower than expected."""
        return self.log["n_solves"] > self.solve_rate * self.k + self.solve_base or self.economy

    def _replan(self, s):
        eco = self._eco()
        if self.plan is not None:
            tgo = self.plan["tgo"] - self.k_since / 50
            if tgo > self.min_rem:
                best = None
                for f in ((1.0,) if eco else self.replan_f):
                    ref = self._plan_ref(f * tgo) if self.K > 0 else None
                    plan = self._solve(s, f * tgo, certify=False, ref=ref)
                    if plan is not None and plan["slack"] >= 1e-3 and self.K > 0:
                        plan = self._scp(s, plan, 1, False)
                    if plan is not None and plan["slack"] < 1e-3 and (best is None or plan["sol"].fuel < best["sol"].fuel):
                        best = plan
                if best is not None:
                    return best
                if self.derate_hi is not None:
                    # use part of the thrust reserve to stay on schedule before stretching the time of flight
                    keep = self.G.thrust_frac
                    self.G.thrust_frac = self.derate_hi
                    try:
                        ref = self._plan_ref(tgo) if self.K > 0 else None
                        plan = self._solve(s, tgo, certify=False, ref=ref)
                        if plan is not None and plan["slack"] >= 1e-3 and self.K > 0:
                            plan = self._scp(s, plan, 1, False)
                    finally:
                        self.G.thrust_frac = keep
                    if plan is not None and plan["slack"] < 1e-3:
                        return plan
                for f in ((1.3,) if eco else (1.3, 1.6)):
                    ref = self._plan_ref(f * tgo) if self.K > 0 else None
                    plan = self._solve(s, f * tgo, certify=False, ref=ref)
                    if plan is not None and plan["slack"] >= 1e-3 and self.K > 0:
                        plan = self._scp(s, plan, 1, False)
                    if plan is not None and plan["slack"] < 1e-3:
                        return plan
        return self._search(s, eco=eco)

    def _search(self, s, refine=6, eco=False):
        """Time-to-go search (grid + golden section + SCP), cheaper in economy mode."""
        plans = {}
        if self.K > 0:
            if self.plan is not None or self.path is None:
                self.path = self._astar(s[:2]) if self.use_astar else np.array([s[:2], [0.0, self.y_gate]])

        def f(t):
            plan = self._solve(s, t, ref=self._path_ref(t) if self.K > 0 else None)
            if plan is not None and self.K > 0:
                plan = self._scp(s, plan, 1, True)
            plans[t] = plan
            return self._cost(plan)

        grid = np.asarray(self.tgo_grid, float)
        if eco:
            grid, refine = grid[::2], 3
        vals = np.array([f(t) for t in grid])
        if not np.isfinite(vals).any():
            return None
        i = int(np.argmin(vals))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        golden_section(f, a, b, tol=1e-3, max_iter=refine)
        best = min((p for p in plans.values() if p is not None), key=self._cost)
        out = best
        if self.tgo_margin > 1.0 + 1e-9:
            longer = self._solve(s, self.tgo_margin * best["tgo"], ref=best["p"] if self.K else None)
            if longer is not None and self.K > 0:
                longer = self._scp(s, longer, 1 if eco else self.n_scp, True)
            out = longer if longer is not None and self._cost(longer) < self._cost(best) + self.longer_tol else best
        if self.K > 0:
            out = self._scp(s, out, 1 if eco else self.n_scp, True)
        return out

    def reset(self):
        super().reset()
        self.burning = False
        self._t_used, self._n_steps, self.economy = 0.0, 0, False

    def act(self, obs, info=None):
        if self.budget_ms is None:
            return self._act(obs, info)
        t0 = time.perf_counter()
        out = self._act(obs, info)
        self._t_used += time.perf_counter() - t0
        self._n_steps += 1
        # economy mode when the running average gets close to the budget: replan less often, fewer candidates
        self.economy = self._n_steps > 100 and 1000.0 * self._t_used / self._n_steps > self.budget_ms
        return out

    def _act(self, obs, info=None):
        if self.cut_one_leg and (obs[6] > 0.5 or obs[7] > 0.5) and self.phase == "TERMINAL":
            s = np.asarray(info["state"], float)
            if abs(s[3]) < 1.6:                       # first leg on the ground: engine off, keep the attitude
                self.k += 1; self.k_since += 1
                self.a_prev = np.array([-1.0, self._attitude(s, 0.0)])
                return self.a_prev
        return super().act(obs, info)

    def _terminal(self, s):
        if self.term2 and (self.hover_possible or self.lowg_term2):
            return self._terminal2(s)
        if not self.hover_possible:
            return super()._terminal(s)
        kx, vmax, kv, _ = self.term
        h = max(s[1] - self.y_td, 0.0)
        vy_ref = -np.sqrt(self.v_td ** 2 + 2 * self.a_term * h)
        if abs(s[0]) > self.x_off:                      # off-centre: slow down the descent
            vy_ref = max(vy_ref, -self.vy_off)
        v_ref = np.array([np.clip(-kx * s[0], -vmax, vmax), vy_ref])
        ff = self.a_term * float(np.clip(s[3] / vy_ref, 0.0, 1.5)) if vy_ref < -self.v_td + 1e-9 else 0.0
        a_cmd = np.array([-self._wind_now(s) + kv * (v_ref[0] - s[2]), -self.g + ff + self.kvy * (vy_ref - s[3])])
        return self._to_action(s, a_cmd, engine=True)

    def _terminal2(self, s):
        """Constant-deceleration (late-ignition) touchdown law: the deceleration that brings the vertical speed to
        v_td exactly at the contact height is a_req = (vy^2 - v_td^2) / (2 h). Free fall while a_req < a_on, then
        thrust g + a_req (self-correcting: a_req is recomputed from the measured state at every step)."""
        kx, vmax, kv, _ = self.term
        h = max(s[1] - self.y_c, 0.02)
        vy = s[3]
        a_req = (vy * vy - self.v_td ** 2) / (2 * h) if vy < -self.v_td else -1.0
        if a_req >= self.a_on:
            self.burning = True
        if self.drift_ign is not None and not self.burning:
            # lateral drift predicted at touchdown if we keep falling: the engine is the only lateral actuator
            t_go = 2 * h / max(abs(vy) + self.v_td, 0.5)
            x_pred = s[0] + s[2] * t_go + 0.5 * self._wind_now(s) * t_go * t_go
            if abs(x_pred) > self.drift_ign:
                self.burning = True
        if abs(s[0]) > self.x_off and h > 0.3:           # off-centre: hold the descent, correct laterally
            self.burning = True
            a_y = -self.g + self.kvy * (-self.vy_off - vy)
        elif self.burning:
            a_y = -self.g + max(a_req, 0.0) + (0.0 if vy < -self.v_td else self.kvy * (-self.v_td - vy))
        else:
            a_y = 0.0
        vx_ref = np.clip(-kx * s[0], -vmax, vmax)
        a_x = -self._wind_now(s) + kv * (vx_ref - s[2])
        if not self.burning:
            # free fall: keep the attitude upright-ish towards the lateral correction, engine off
            theta = np.clip(np.arctan2(-a_x, -self.g), -0.3, 0.3)
            return np.array([-1.0, self._attitude(s, theta)])
        return self._to_action(s, np.array([a_x, a_y]), engine=True)

    def _throttle(self, s, a_cmd):
        if self.hover_possible and self.phase == "TERMINAL":
            d = np.array([-np.sin(s[4]), np.cos(s[4])])
            p = float(max(a_cmd @ d, 0.0) * s[6] / self.p.F)
            if p < 0.5:                                 # below the minimum: pulses (free fall otherwise)
                self.sd_main += p
                if self.sd_main >= 0.5:
                    self.sd_main -= 0.5
                    return 0.5
                return 0.0
            self.sd_main = 0.0
            return float(min(p, 1.0))
        return super()._throttle(s, a_cmd)


# ---------------------------------------------------------------------- settings
_V = dict(longer_tol=1.0, tgo_margin=1.0, replan_every=10, short_y=2.0, short_t=0.4, min_rem=0.25,
          tgo_grid=(0.4, 0.7, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), lead=0.2, y_gate=1.0, t_vert=1.0,
          derate=0.85, term2=True, lowg_term2=True, w_alt=0.05, brake_a=2.0, drift_ign=0.3, a_on=3.5, a_safe=3.5,
          budget_ms=40.0)
TUNED = {
    # open approaches (no hazard close to the pad): no vertical final segment
    "S01": dict(_V, t_vert=0.0), "S06": dict(_V, t_vert=0.0),
    # hazards or strong crosswind near the pad: aligned, upright and slow laterally below 2.5 m only
    "S02": dict(_V, t_vert=0.0, y_corr=2.5), "S03": dict(_V, t_vert=0.0, y_corr=2.5),
    "S04": dict(_V, t_vert=0.0, y_corr=2.5), "S09": dict(_V, t_vert=0.0, y_corr=2.5),
    # canyon: enter slowly and stay in a narrow, upright corridor below the wall tops
    "S05": dict(_V, vx_max=2.5, a_safe=4.5, y_corr=5.5),
    # S07 (low gravity), S08 (heavy gravity, rock and ledge), S10 (storm): vertical final segment (default)
}


def make_policy(spec, legacy=False, **kw):
    """Leaderboard entry point. Default: the fuel-lean controller with the settings of the scenario
    (selected on training seeds). legacy=True gives the first Question-5 controller (HazardCascade)."""
    if legacy:
        return HazardCascade(spec, **kw)
    cfg = dict(TUNED.get(spec.get("sid"), _V))
    cfg.update(kw)
    return FastLander(spec, **cfg)
