# Linux (Colab T4) vs Windows (RTX 3060) on the same dev tasks — reference only

Run before AMENDMENT-2 made Linux the only platform; not part of any result. Arm: frozen + harness + termination rules,
dev layouts 99200–99201 (10 tasks). Windows: `runs/lang/free-frozterm-99200` (November). Linux: Colab T4, commit c810db1.

- Pass/fail agreed on 9 of 10 tasks; SPL within ±0.03 on 7 of the 8 tasks where both passed (one Windows episode took a
  14.1 m detour that the Linux one did not: SPL 0.47 vs 0.81).
- The disagreement (99201, task-200, "find the green ball in the next room"): on Linux the first scan already reported a
  fully visible green ball (explore ended after 0.4 s) where Windows explored for 42 s first. The approach then started
  from the far side of a doorway and was stopped by the clearance guard. The renderers (EGL on Linux, Windows OpenGL)
  produce slightly different frames, and the RGB threshold detector responded differently.
- Conclusion: the platform can change outcomes through perception, which is why all held-out repeats run on one
  platform (AMENDMENT-2).
