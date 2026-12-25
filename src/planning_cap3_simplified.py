"""Prespecified simplification candidates, separate from frozen V5.1 ablations.

Current cohorts use origin/departure-stage or exact present co-location only.
No prospective trace buckets are constructed. Physical profile traces remain
necessary for the evaluator; absence of future relation buckets is not absence
of model-based prediction. The second candidate also removes outsider ranking.
"""
from planning_v51_knowledge_ablation import Problem as StageProblem
from relational_planning_v51 import Policy as BasePolicy


class CurrentProblem(StageProblem):
    def __init__(self, env, no_outsider=False):
        super().__init__(env, 'stage')
        self.no_outsider = no_outsider

    def cohorts(self, best):
        buckets = {}
        for k, truck in enumerate(self.ids):
            request = self.env.requests[truck]
            arc = request['route_arcs'][self.env.index[truck]]
            offset = round(float(self.env.offset[truck]), 5)
            buckets.setdefault(('location', arc, offset), []).append(k)
            if not self.env.departed[truck]:
                buckets.setdefault(('origin', request['origin']), []).append(k)
        groups = set()
        for bucket in buckets.values():
            if 2 <= len(bucket) <= 12:
                groups.add(tuple(bucket))
            for j in range(0, len(bucket), self.env.cap):
                chunk = tuple(bucket[j:j+self.env.cap])
                if 2 <= len(chunk) <= 12:
                    groups.add(chunk)
        return sorted(groups, key=lambda g: (-len(g), g))

    def pair_potential(self, traces, outside):
        return 0. if self.no_outsider else super().pair_potential(traces, outside)


class Policy(BasePolicy):
    def __init__(self, mode='current', budget=512):
        assert mode in ['current', 'current_no_outsider']
        super().__init__('relation_rollout', budget)
        self.problem_class = lambda env: CurrentProblem(env, mode=='current_no_outsider')
