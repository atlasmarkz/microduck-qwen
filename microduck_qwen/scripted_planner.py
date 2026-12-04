"""Baseline B1 of protocol v1: a scripted planner with the same harness and no VLM.

It runs the skill sequence the task definition implies, one skill per decision, then `done`:
  * "find the <colour> ball in another room ...": explore(colour) -> approach(colour, nearest) [-> return_home] -> done
  * "approach the leftmost ball ... and return": approach(<colour of the leftmost ball in the current frame>, leftmost)
    -> return_home -> done; the colour comes from the same RGB ball proposals the harness uses, never from the scene
  * "move forward/back N cm": move -> done
The target colour is read from the task definition (it is what the instruction names), so B1 measures the harness with
perfect language understanding and no adaptive decisions: what the VLM adds or loses relative to plain rules.
The per-episode state (plan, current candidates) is thread-local, so layouts evaluated in parallel threads
(`agent_eval --parallel`) each keep their own episode.
"""

import threading


class ScriptedPlanner:
    adapter = None
    model_name = "scripted-B1"

    def __init__(self):
        self._state = threading.local()

    @property
    def plan(self):
        return getattr(self._state, "plan", [])

    @property
    def candidates(self):
        return getattr(self._state, "candidates", [])

    def begin(self, specs):
        self._state.plan = [dict(spec) for spec in specs]

    def observe(self, candidates):
        self._state.candidates = candidates or []

    def _action(self, spec):
        if "teacher_nearest" in spec or "teacher_color" in spec:
            return {"action": "approach", "color": spec.get("teacher_nearest") or spec.get("teacher_color"),
                    "selector": "nearest"}
        if "teacher_target" in spec:
            balls = [c for c in self.candidates if c.get("kind", "ball") == "ball" and c.get("color") and c.get("bbox")]
            if not balls:
                return {"action": "stop"}  # nothing to approach in view: end rather than guess
            pick = min(balls, key=lambda c: c["bbox"][0]) if spec["teacher_target"] == "left" \
                else max(balls, key=lambda c: c["bbox"][2])
            action = {"action": "approach", "color": pick["color"],
                      "selector": "leftmost" if spec["teacher_target"] == "left" else "rightmost"}
            if pick["color"] == "yellow":
                action["kind"] = "ball"
            return action
        return {key: value for key, value in spec.items() if not key.startswith("teacher_")}

    def predict(self, instruction, image, memory):
        index = len(memory.get("completed", []))
        action = self._action(self.plan[index]) if index < len(self.plan) else {"action": "done"}
        return {"instruction": instruction, "raw": None, "latency_s": 0.0, "model": self.model_name,
                "adapter": None, "action": action}
