"""Phase 2 (Question 4): Benchmark B2 for the cascade controller, the Gymnasium heuristic and PPO.

Usage (from the starter-kit root):  python scripts/phase2_results.py [n_seeds] [out_dir]
Records, for every episode, the outcome, the score, the fuel, the touchdown speed, the mean AND maximum
computation time per control step, and (cascade only) the number and duration of the SOCP solves.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lander.env import FuelLander, score_episode           # noqa: E402
from lander.scenarios import B2_CONDITIONS, B2_SEEDS        # noqa: E402
from lander.evaluate import get_factory                     # noqa: E402

POLICIES = {"cascade": "lander.controllers:make_cascade",
            "heuristic": os.path.join(ROOT, "submissions", "baseline_heuristic.py"),
            "ppo": os.path.join(ROOT, "submissions", "baseline_ppo.py")}


def episode(env, pol, seed):
    obs, info = env.reset(seed=seed)
    pol.reset()
    tmax, ttot = 0.0, 0.0
    solve_t = []
    if hasattr(pol, "G"):                                    # time every SOCP solve of the cascade
        orig = pol.G.solve

        def timed(*a, **k):
            t0 = time.perf_counter(); out = orig(*a, **k); solve_t.append(time.perf_counter() - t0)
            return out
        pol.G.solve = timed
    traj = []
    for k in range(env.scenario.max_steps + 5):
        t0 = time.perf_counter()
        a = np.asarray(pol.act(obs, info), float).reshape(2)
        dt = time.perf_counter() - t0
        tmax, ttot = max(tmax, dt), ttot + dt
        traj.append(np.r_[info["state"], a])
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    if hasattr(pol, "G"):
        pol.G.solve = orig
    out = info["outcome"] or "timeout"
    touch = info["touch"] or {}
    return dict(seed=int(seed), outcome=out, score=score_episode(out, env.fuel), fuel=float(env.fuel),
                vy_td=float(touch.get("vy", np.nan)), x_td=float(touch.get("x", np.nan)), t=float(info["t"]),
                ms_mean=1e3 * ttot / (k + 1), ms_max=1e3 * tmax, n_solves=len(solve_t),
                solve_ms_mean=1e3 * float(np.mean(solve_t)) if solve_t else np.nan,
                solve_ms_max=1e3 * float(np.max(solve_t)) if solve_t else np.nan), np.array(traj)


def worker(args):
    import warnings
    warnings.filterwarnings("ignore")
    name, cond, seeds = args
    sc = B2_CONDITIONS[cond]
    env = FuelLander(sc)
    pol = get_factory(POLICIES[name])(sc.public_dict())
    rows = []
    for s in seeds:
        r, _ = episode(env, pol, s)
        r.update(policy=name, condition=cond)
        rows.append(r)
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "..", "report", "figures")
    os.makedirs(out_dir, exist_ok=True)
    seeds = list(B2_SEEDS)[:n]
    jobs = [(p, c, seeds[i::2]) for p in POLICIES for c in B2_CONDITIONS for i in range(2)]
    t0 = time.time()
    with Pool(2) as pool:
        rows = [r for rs in pool.map(worker, jobs) for r in rs]
    print(f"wall {time.time() - t0:.0f} s")
    with open(os.path.join(out_dir, "results_b2.json"), "w") as f:
        json.dump(rows, f, indent=0, default=float)
    for p in POLICIES:
        for c in B2_CONDITIONS:
            rs = [r for r in rows if r["policy"] == p and r["condition"] == c]
            succ = [r for r in rs if r["outcome"] == "success"]
            print(f"{p:9s} {c:8s} success {np.mean([r['outcome'] == 'success' for r in rs]):.2f} "
                  f"score {np.mean([r['score'] for r in rs]):6.1f} fuel(succ) "
                  f"{np.mean([r['fuel'] for r in succ]) if succ else np.nan:.2f} "
                  f"ms mean {np.mean([r['ms_mean'] for r in rs]):.2f} max {np.max([r['ms_max'] for r in rs]):.0f}")
