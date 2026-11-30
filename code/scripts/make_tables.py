"""Write the LaTeX tables of the report from the JSON results (report/tables/*.tex)."""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(ROOT, "..", "report")
TAB = os.path.join(REPORT, "tables") if os.path.isdir(REPORT) else os.path.join(ROOT, "tables")
os.makedirs(TAB, exist_ok=True)


def find(name):
    """Results are read from code/results first, then from the report figure folder."""
    for d in (os.path.join(ROOT, "results"), os.path.join(REPORT, "figures"), os.path.join(ROOT, "figures")):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(name)
sys.path.insert(0, ROOT)
from lander.pointmass import B1_CASES  # noqa: E402


def w(name, s):
    with open(os.path.join(TAB, name), "w") as f:
        f.write(s)


# ------------------------------------------------------------------ B1
R = json.load(open(find("results_phase1.json")))
rows = R["b1"]["cert"]; rows_nc = {r["case"]: r for r in R["b1"]["nocert"]}
L = []
for r in rows:
    c = B1_CASES[r["case"]]
    nc = rows_nc[r["case"]]
    d = f"{r['d_land']:.3f}" if r["d_land"] > 1e-3 else "0"
    ds = f"{r['d_star']:.3f}" if r["d_star"] is not None else "--"
    L.append(f"{r['case']} & "
             f"{r['tf']:.2f} & {1e3 * r['fuel']:.1f} & {d} & {ds} & {r['viol_T']:.3f} & {1e3 * r['viol_gs']:.1f} & "
             f"{r['rel_gap']:.0e} & {1e3 * r['t_solve']:.0f} & "
             f"{1e3 * nc['fuel']:.1f} & {nc['rel_gap']:.2f} & {nc['viol_T']:.1f} & {nc['real_engine_pos_err']:.2f} & "
             f"{'\\cmark' if r['landed'] else '\\xmark'}\\\\")
ok = rows
L.append("\\midrule")
L.append(f"\\textbf{{all}} & & {1e3 * np.mean([r['fuel'] for r in ok]):.1f} & & & "
         f"{max(r['viol_T'] for r in ok):.3f} & {1e3 * max(r['viol_gs'] for r in ok):.1f} & "
         f"{max(r['rel_gap'] for r in ok):.0e} & {1e3 * np.mean([r['t_solve'] for r in ok]):.0f} & "
         f"{1e3 * np.mean([r['fuel'] for r in R['b1']['nocert']]):.1f} & {max(r['rel_gap'] for r in R['b1']['nocert']):.2f} & "
         f"{max(r['viol_T'] for r in R['b1']['nocert']):.1f} & {max(r['real_engine_pos_err'] for r in R['b1']['nocert']):.2f} & "
         f"{sum(r['landed'] for r in ok)}/20\\\\")
w("b1.tex", "\n".join(L).replace("e-0", "e-").replace("0e+00", "0"))

# ------------------------------------------------------------------ B2
B = json.load(open(find("results_b2.json")))
conds = ["nominal", "heavy", "light", "gusty", "storm"]
names = {"cascade": "LCvx cascade (ours)", "heuristic": "Gymnasium heuristic", "ppo": "PPO (RL)"}
L = []
for p in ["cascade", "heuristic", "ppo"]:
    cells = []
    for c in conds:
        rs = [r for r in B if r["policy"] == p and r["condition"] == c]
        su = [r for r in rs if r["outcome"] == "success"]
        cells.append(f"{100 * len(su) / len(rs):.0f} & {np.mean([r['fuel'] for r in su]):.2f}")
    rs = [r for r in B if r["policy"] == p]
    su = [r for r in rs if r["outcome"] == "success"]
    fails = {}
    for r in rs:
        if r["outcome"] != "success":
            fails[r["outcome"]] = fails.get(r["outcome"], 0) + 1
    fs = ", ".join(f"{k.replace('_', '-')} {v}" for k, v in sorted(fails.items(), key=lambda x: -x[1]))
    L.append(f"{names[p]} & " + " & ".join(cells) +
             f" & {100 * len(su) / len(rs):.1f} & {np.mean([r['score'] for r in rs]):.1f} & "
             f"{np.mean([r['ms_mean'] for r in rs]):.2f} / {np.max([r['ms_max'] for r in rs]):.0f}\\\\")
w("b2.tex", "\n".join(L))
cas = [r for r in B if r["policy"] == "cascade"]
print("cascade solves/episode", np.mean([r["n_solves"] for r in cas]), "solve ms", np.nanmean([r["solve_ms_mean"] for r in cas]),
      "max", np.nanmax([r["solve_ms_max"] for r in cas]))

# ------------------------------------------------------------------ ablation (final controller, seeds 300-319)
RES = os.path.join(ROOT, "results")
abl = [("phase3_v2_full", "\\textbf{final controller}"),
       ("phase3_v2_no_coast", "-- coasting (engine off)"),
       ("phase3_v2_no_term2", "-- late ignition"),
       ("phase3_v2_no_brake", "-- lateral speed cap"),
       ("phase3_v2_no_shaping", "-- approach shaping"),
       ("phase3_v2_no_robust", "-- robust tightening"),
       ("phase3_v2_no_hazard", "-- hazard avoidance"),
       ("phase3_v2_no_wind", "-- wind model"),
       ("phase3_v2_no_astar", "-- A$^*$ guess"),
       ("phase3_abl_full", "first version"),
       ("phase3_abl_baseline", "Phase-2 cascade")]
sids = [f"S{i:02d}" for i in range(1, 11)]
L = []
for key, label in abl:
    f = os.path.join(RES, f"{key}.json")
    if not os.path.exists(f):
        continue
    D = json.load(open(f))
    S, ep = D["summary"], D["episodes"]
    if key == "phase3_abl_full":
        L.append("\\midrule")
    cells = []
    for sid in sids:
        d = S[sid]
        hz = f"\\,{{\\scriptsize({100 * d['hazard']:.0f})}}" if d["hazard"] > 0 else ""
        cells.append(f"{d['score']:.0f}{hz}")
    fuel = np.mean([r["fuel"] for r in ep if r["outcome"] == "success"])
    L.append(f"{label} & " + " & ".join(cells) + f" & \\textbf{{{S['mean']['score']:.1f}}} & "
             f"{100 * S['mean']['success']:.1f} & {100 * S['mean']['hazard']:.1f} & {fuel:.2f}\\\\")
w("ablation.tex", "\n".join(L))
print(open(os.path.join(TAB, "ablation.tex")).read())
