"""Selected capacity-three planner, based on the archived matched experiments."""
from planning_v51_knowledge_ablation import Policy as Implementation

SELECTED_METHOD = 'stage'

class Policy:
    def __init__(self, budget=512):
        self._policy = Implementation('stage', budget)
    @property
    def logs(self):
        return self._policy.logs
    def action(self, env):
        if env.cap != 3:
            raise ValueError("This planner is validated for maximum platoon size 3; set env.cap=3.")
        return self._policy.action(env)
