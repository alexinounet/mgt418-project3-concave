# MGT-418 Project 3 — Spacecraft landing (Group 24, team *concave*)

- `code/` — code of the Moodle submission (Phases 1–3: `lander/`, `scripts/`, `submissions/`, `results/`).
- `leaderboard/` — exact content of the zip submitted to Codabench (public score 85.87):
  `submission.py` + `lander/` + `team_guidance/`. To rebuild the zip: `cd leaderboard && zip -r ../leaderboard_submission.zip .`

Quick check (from `code/`): `pip install -r requirements.txt` then
`python -m lander.evaluate --policy submissions/submission.py --split public`.
Controllers in `submission.py`: `FastLander` (final, default) and `HazardCascade` (first version, `make_policy(spec, legacy=True)`).
