# The research loop: gates, budgets and stopping rules

Written 2026-12-24, before the first gate runs. The user asked for an autonomous loop on Colab: theory first, then fast tests with small
models, then the formal experiment once the effect is confirmed. A gate's rule is not changed after its data are seen; a failed gate is recorded here
and changes the direction. Every gate appends one line to the log at the end.

| Gate | Question | Cost | Pass |
|---|---|---|---|
| 0 Theory | Is there a reason it must help? | none | done: `THEORY-TEAM-DECISION.md` |
| 1 Detector | Can the missed goals be seen without more false alarms? | about 1 CU | removes at least 40% of missed views (`analyze_detector.py`) |
| 2 Replay | On logged paths, does the gate-1 detector with the full decision rule beat the current detector at its best fixed threshold? (Synthetic paths do not count: there the rule alone is already known to give 0 to 2.6 points.) | none to 5 CU | at least +3 points, scene bootstrap above 0 |
| 3 Small closed loop | Does it hold when the robot acts on it? 160 train episodes, paired with Co-NavGPT and with Co-NavGPT at its tuned threshold | about 10 CU per method | at least +5 points over both |
| 4 Formal | Same frozen code on HM3D v0.2 val, 1000 episodes, paired | about 40 CU per method | above Co-NavGPT at p < 0.05, and above 74.6 SR (DM3-Nav) |

- Gates 1-3 use the train split only. Val is touched once, at gate 4, by a frozen commit.
- Smallest model that can answer: gate 1 has no VLM. In gate 3 a smaller VLM may be used only if all arms use the same one.
- No compute units are bought. Before gate 4 the user confirms the balance, because one method takes about 40 CU.
- A gate that fails twice with different methods ends the current question; the next question is written down before new code.
- "Meets a top venue's bar" means gate 4 passed, ablations for every claimed part, a novelty check, and a comparison with single-robot methods. It does
  not mean acceptance, which nobody can promise.

## Log

- 2026-12-24 gate 0: stop checks alone are not enough (0 to 2 points); missed goals are the lever. Pilot labels corrected.
