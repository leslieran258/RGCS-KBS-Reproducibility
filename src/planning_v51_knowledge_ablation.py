"""V5.1 proposal-only ablations; identical prefix, profiles and exact objective."""
from relational_planning_v51 import RestrictedRollout as Full,Policy as Base
from planning_relation_ablation import Problem as Spatial

class Problem(Full):
    def __init__(self,env,mode):super().__init__(env);self.mode=mode
    adjacency=Spatial.adjacency
    def pairs(self,knowledge):
        pairs=super().pairs(knowledge)
        if self.mode in ['none','full']:return pairs
        ad=self.adjacency();return [(i,j) for i,j in pairs if ad[i,j]]
    def ranked_moves(self,best,knowledge):
        if self.mode in ['none','full']:return super().ranked_moves(best,knowledge)
        return Spatial.ranked_moves(self,best,knowledge)
    def cohorts(self,best):
        groups=super().cohorts(best)
        if self.mode=='full':return groups
        if self.mode=='none':return []
        ad=self.adjacency()
        # Static current-state edge evidence restricts prospective cohort
        # proposals. Exact full-system acceptance, caps and actions unchanged.
        return [g for g in groups if all(ad[i,j] for i in g for j in g if i!=j)]

class Policy(Base):
    def __init__(self,mode,budget=512):
        super().__init__('central_rollout' if mode=='none' else 'relation_rollout',budget);self.mode=mode
        self.problem_class=lambda env:Problem(env,mode)
