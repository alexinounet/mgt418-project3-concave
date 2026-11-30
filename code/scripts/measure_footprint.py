"""Question 5.3 (failure analysis): measure the real in-flight footprint of the lander in Box2D.

For every simulation step of the given episodes, the vertices of the body and leg fixtures are transformed to
world coordinates and the largest lateral distance to the centre of mass is recorded, together with the tilt.
This is compared with the bounding-box half-width R_X = 1.0 m used for the Minkowski inflation.
Usage (from the starter-kit root):  python scripts/measure_footprint.py
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "submissions"))
from lander.env import FuelLander          # noqa: E402
from lander.scenarios import SCENARIOS     # noqa: E402
from lander.params import R_X              # noqa: E402
import submission as SUB                   # noqa: E402


def half_extent(env):
    c = env.lander.position
    pts = [b.transform * v for b in [env.lander] + env.legs for f in b.fixtures for v in f.shape.vertices]
    return max(abs(p[0] - c[0]) for p in pts)


rows = []
for sid, seed in [("S05", 202)] + [(s, 300 + i) for s in ("S01", "S03", "S05", "S10") for i in range(3)]:
    env = FuelLander(sid)
    pol = SUB.make_policy(SCENARIOS[sid].public_dict())
    obs, info = env.reset(seed=seed); pol.reset()
    for k in range(1000):
        a = pol.act(obs, info)
        airborne = not (obs[6] > 0.5 or obs[7] > 0.5)
        if airborne and k > 5:
            rows.append((sid, seed, abs(float(info["state"][4])), half_extent(env)))
        obs, r, te, tr, info = env.step(a)
        if te or tr:
            break
    if (sid, seed) == ("S05", 202):
        last = rows[-1]
        print(f"S05 seed 202 ({info['outcome']}): half-width at contact {last[3]:.3f} m, tilt {np.degrees(last[2]):.1f} deg")
tilt = np.degrees(np.array([r[2] for r in rows])); hw = np.array([r[3] for r in rows])
out = {}
for lo, hi in [(0, 3), (3, 10), (10, 20), (20, 35)]:
    m = (tilt >= lo) & (tilt < hi)
    if m.any():
        out[f"{lo}-{hi} deg"] = dict(n=int(m.sum()), max=float(hw[m].max()), mean=float(hw[m].mean()))
        print(f"tilt {lo:2d}-{hi:2d} deg: max half-width {hw[m].max():.3f} m, mean {hw[m].mean():.3f} m (n={m.sum()})")
print(f"R_X used for inflation: {R_X} m; overall max {hw.max():.3f} m")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(dict(R_X=R_X, by_tilt=out, max=float(hw.max())), open(os.path.join(ROOT, "results", "footprint.json"), "w"), indent=1)
