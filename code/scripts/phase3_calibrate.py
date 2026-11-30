"""Question 5.2: empirical calibration of the tracking-error tube on TRAINING seeds.

For every plan of every episode we record the deviation e(t) = r_flown(t) - r_plan(t) at the lag t since the
plan was computed (POWERED phase only), and compare its 95 % quantile per lag with the Gaussian model of the
controller (1.960 sigma for the 95% absolute-error quantile; the controller uses 1.645 sigma for one-sided constraints). Usage:
    python scripts/phase3_calibrate.py [n_seeds] [first_seed] [kwargs-json]
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "submissions"))
from lander.env import FuelLander          # noqa: E402
from lander.scenarios import SCENARIOS     # noqa: E402

LAGS = np.arange(0.1, 2.05, 0.1)


def plan_at(plan, t):
    tp = np.arange(len(plan["p"])) * plan["dt"]
    return np.array([np.interp(t, tp, plan["p"][:, 0]), np.interp(t, tp, plan["p"][:, 1])])


def worker(args):
    import warnings
    warnings.filterwarnings("ignore")
    import submission
    sid, seeds, kw = args
    env = FuelLander(sid)
    pol = submission.make_policy(SCENARIOS[sid].public_dict(), **kw)
    devs = []                                   # (lag, ex, ey)
    for seed in seeds:
        obs, info = env.reset(seed=seed); pol.reset()
        plans = []                              # (k0, plan)
        traj = []
        for k in range(1000):
            a = pol.act(obs, info)
            if pol.plan is not None and (not plans or plans[-1][1] is not pol.plan):
                plans.append((k - pol.k_since + 1, pol.plan))
            traj.append((k, info["state"][:2].copy(), pol.phase))
            obs, r, te, tr, info = env.step(a)
            if te or tr:
                break
        for j, (k0, P) in enumerate(plans):
            k_end = plans[j + 1][0] if j + 1 < len(plans) else len(traj)
            for k, p, ph in traj:
                if not (k0 <= k < k_end):
                    continue
                lag = (k - k0) / 50
                if ph != "POWERED" or lag <= 0 or lag > LAGS[-1] + 0.05 or lag > P["tgo"]:
                    continue
                e = p - plan_at(P, lag)
                devs.append((lag, e[0], e[1]))
    return sid, devs, pol._mx.tolist(), pol._my.tolist(), pol._tq.tolist()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    seeds = list(range(s0, s0 + n))
    with Pool(2) as pool:
        out = pool.map(worker, [(sid, seeds, kw) for sid in SCENARIOS])
    res = {}
    for sid, devs, mx, my, tq in out:
        d = np.array(devs)
        q = []
        for L in LAGS:
            m = np.abs(d[:, 0] - L) < 0.05
            q.append((float(np.quantile(np.abs(d[m, 1]), 0.95)) if m.any() else np.nan,
                      float(np.quantile(np.abs(d[m, 2]), 0.95)) if m.any() else np.nan))
        q = np.array(q)
        abs_factor = norm.ppf(0.975) / norm.ppf(0.95)
        res[sid] = dict(lags=LAGS.tolist(), qx=q[:, 0].tolist(), qy=q[:, 1].tolist(),
                        model_x=np.interp(LAGS, tq, mx).tolist(), model_y=np.interp(LAGS, tq, my).tolist(),
                        model_abs95_x=(abs_factor * np.interp(LAGS, tq, mx)).tolist(),
                        model_abs95_y=(abs_factor * np.interp(LAGS, tq, my)).tolist())
        print(sid, "q95 x", np.round(q[[1, 4, 9, 19], 0], 2), "model", np.round(np.interp(LAGS[[1, 4, 9, 19]], tq, mx), 2),
              "| q95 y", np.round(q[[1, 4, 9, 19], 1], 2), "model", np.round(np.interp(LAGS[[1, 4, 9, 19]], tq, my), 2))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "calibration.json"), "w") as f:
        json.dump(res, f)
