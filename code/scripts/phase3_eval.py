"""Question 5: evaluate the submission (or an ablated variant) on the challenge scenarios.

Usage (from the starter-kit root):
    python scripts/phase3_eval.py NAME '{"robust": false}' [n_seeds] [first_seed] [scenarios]
Writes results/phase3_NAME.json (one row per episode, with the flown trajectory summary).
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "submissions"))
from lander.env import FuelLander                       # noqa: E402
from lander.scenarios import SCENARIOS                  # noqa: E402
from lander.evaluate import run_episode                 # noqa: E402


def worker(args):
    import warnings
    warnings.filterwarnings("ignore")
    import importlib
    sid, seeds, kw = args
    kw = dict(kw)
    mod = importlib.import_module(kw.pop("_module", "submission"))
    env = FuelLander(sid)
    pol = mod.make_policy(SCENARIOS[sid].public_dict(), **kw)
    rows = []
    for s in seeds:
        r, _, traj = run_episode(env, pol, s)
        r["max_track"] = float(np.max(pol.log["track_err"])) if pol.log.get("track_err") else np.nan
        rows.append(r)
    return rows


def summarize(rows):
    out = {}
    for sid in dict.fromkeys(r["scenario"] for r in rows):
        rs = [r for r in rows if r["scenario"] == sid]
        out[sid] = dict(score=float(np.mean([r["score"] for r in rs])),
                        success=float(np.mean([r["outcome"] == "success" for r in rs])),
                        hazard=float(np.mean([r["outcome"] == "hazard" for r in rs])),
                        other=float(np.mean([r["outcome"] not in ("success", "hazard") for r in rs])),
                        fuel=float(np.mean([r["fuel"] for r in rs])),
                        ms=float(np.mean([r["policy_ms"] for r in rs])))
    out["mean"] = dict(score=float(np.mean([r["score"] for r in rows])),
                       success=float(np.mean([r["outcome"] == "success" for r in rows])),
                       hazard=float(np.mean([r["outcome"] == "hazard" for r in rows])),
                       ms=float(np.mean([r["policy_ms"] for r in rows])))
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    sids = sys.argv[5].split(",") if len(sys.argv) > 5 else list(SCENARIOS)
    seeds = list(range(s0, s0 + n))
    jobs = [(sid, seeds[i::2], kw) for sid in sids for i in range(2)]
    t0 = time.time()
    with Pool(2) as pool:
        rows = [r for rs in pool.map(worker, jobs) for r in rs]
    summ = summarize(rows)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"phase3_{name}.json"), "w") as f:
        json.dump(dict(config=kw, seeds=seeds, summary=summ, episodes=rows), f, indent=0, default=float)
    print(f"{name} {kw}  wall {time.time() - t0:.0f}s")
    for sid, d in summ.items():
        print(f"  {sid:5s} score {d['score']:6.1f} succ {d['success']:.2f} haz {d['hazard']:.2f} "
              f"other {d.get('other', float('nan')):.2f} fuel {d.get('fuel', float('nan')):.2f} ms {d['ms']:.1f}")
    bad = [(r["scenario"], r["seed"], r["outcome"]) for r in rows if r["outcome"] != "success"]
    print("  failures:", bad)
