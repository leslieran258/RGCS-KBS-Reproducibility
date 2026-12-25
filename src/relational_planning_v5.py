"""Finite-batch rule insurance plus knowledge-guided coherent cohort moves.

One public batch contains one job per truck in this simulator. Before all jobs
are revealed, BOTH planner variants execute the same cost-aware rule. Once the
batch is fully revealed, exact remaining-score acceptance protects its return.
This is not a claim of insurance for continuous unknown-demand streams.
"""
import itertools
import numpy as np
from relational_planning_v4 import RestrictedRollout as PairProblem,adaptive
from relational_rollout_si6_fast import Policy as BasePolicy
from learning_development_rules import choose

class RestrictedRollout(PairProblem):
    def local_value(self,traces):
        self.group_surrogates+=1;x=np.stack([t[0] for t in traces],axis=1);n=len(traces)
        same=(x[:,:,0,None]==x[:,None,:,0])&(x[:,:,1,None]==x[:,None,:,1])&(x[:,:,2,None]==x[:,None,:,2])&(x[:,:,0,None]>=0)
        ranks=(same*np.tril(np.ones((n,n)),k=-1)[None]).sum(-1).astype(int);chunk=ranks//self.env.cap
        members=same&(chunk[:,:,None]==chunk[:,None,:]);sizes=members.sum(-1);minimum=np.where(members,x[:,None,:,4],np.inf).min(-1)
        eta=np.where(sizes>1,(.4+np.maximum(0,sizes-2)*.5)/np.maximum(1,sizes),0.)
        return float(sum(t[1] for t in traces)+np.sum(x[:,:,5]*eta*np.minimum(x[:,:,3],minimum)/np.maximum(x[:,:,3],1e-12)))
    def pair_potential(self,traces,outside):
        if not outside:return 0.
        x=np.stack([t[0] for t in traces],axis=1);y=np.stack([t[0] for t in outside],axis=1)
        same=(x[:,:,0,None]==y[:,None,:,0])&(x[:,:,1,None]==y[:,None,:,1])&(x[:,:,2,None]==y[:,None,:,2])&(x[:,:,0,None]>=0)
        joint=np.minimum(x[:,:,4,None],y[:,None,:,4])
        own=x[:,:,5,None]*np.minimum(x[:,:,3,None],joint)/np.maximum(x[:,:,3,None],1e-12)
        other=y[:,None,:,5]*np.minimum(y[:,None,:,3],joint)/np.maximum(y[:,None,:,3],1e-12)
        # Pair heuristic is intentionally approximate and non-additive. It is
        # never a full-system score, acceptance test or optimality bound.
        return float(.4/len(traces)*np.sum(same*(own+other)))
    def cohorts(self,best):
        groups=set();x=np.stack([self.traces[i][j][0] for i,j in enumerate(best)],axis=1)
        states=[[(self.env.requests[i]['route_arcs'][self.env.index[i]],round(float(self.env.offset[i]),5)) for i in self.ids]]
        states += [[tuple(v[:3]) if v[0]>=0 else None for v in tick] for tick in x]
        for state in states:
            buckets={}
            for k,key in enumerate(state):
                if key is not None:buckets.setdefault(key,[]).append(k)
            for group in buckets.values():
                if 2<=len(group)<=12:groups.add(tuple(group))
                for j in range(0,len(group),self.env.cap):
                    chunk=tuple(group[j:j+self.env.cap])
                    if 2<=len(chunk)<=12:groups.add(chunk)
        return sorted(groups,key=lambda g:(-len(g),g))
    def optimize(self,knowledge=True,budget=512):
        self.group_surrogates=0
        if not knowledge:return super().optimize(False,budget)
        best,value=super().optimize(True,budget//2)
        if not self.ids:return best,value
        selected=[self.traces[i][j] for i,j in enumerate(best)];moves=[]
        for group in self.cohorts(best):
            outside=[t for i,t in enumerate(selected) if i not in group];baseline=[selected[i] for i in group]
            reference=self.local_value(baseline)+self.pair_potential(baseline,outside)
            common=set(self.options[group[0]])
            for i in group[1:]:common &= set(self.options[i])
            for option in sorted(common):
                indices=[self.options[i].index(option) for i in group]
                if all(best[i]==j for i,j in zip(group,indices)):continue
                traces=[self.traces[i][j] for i,j in zip(group,indices)]
                delta=self.local_value(traces)+self.pair_potential(traces,outside)-reference
                moves.append((delta,group,tuple(indices)))
        for _,group,indices in sorted(moves,key=lambda m:(-m[0],m[1],m[2])):
            if self.evaluations>=budget:break
            candidate=best.copy()
            for i,j in zip(group,indices):candidate[i]=j
            score=self.score(candidate)
            if score>value+1e-9:best,value=candidate,score
        return best,value

class Policy(BasePolicy):
    problem_class=RestrictedRollout
    def __init__(self,kind,budget=512):super().__init__(kind,budget);self.prefix_known=set()
    def action(self,env):
        known={i for i,r in enumerate(env.requests) if r['release_min']<=env.time}
        if len(known)<env.n:
            if known!=self.prefix_known:
                self.logs.append(dict(time=env.time,phase='shared cost-aware rule prefix',observed_requests=len(known),candidate_evaluations=0,group_surrogate_evaluations=0));self.prefix_known=known
            return choose(env,'cost_aware_batch',np.random.default_rng(0))
        if known!=self.known or not self.plan:
            problem=self.problem_class(env);indices,value=problem.optimize(self.kind=='relation_rollout',self.budget)
            self.plan={i:(problem.options[k][j],env.time) for k,(i,j) in enumerate(zip(problem.ids,indices))};self.known=known
            self.logs.append(dict(time=env.time,phase='fully revealed finite batch planning',observed_active=len(problem.ids),candidate_evaluations=problem.evaluations,group_surrogate_evaluations=getattr(problem,'group_surrogates',0),predicted_remaining_reward=value))
        a=np.zeros(env.n,dtype=int);mask=env.action_mask()
        for i,(option,start) in self.plan.items():
            if env.completed[i]:continue
            cruise,delay,fast,medium=option;tick=int(round((env.time-start)/10))
            if tick<delay:a[i]=0
            elif cruise>=4:
                remaining=sum(env.length[x] for x in env.requests[i]['route_arcs'][env.index[i]:])-env.offset[i]
                a[i]=adaptive(env,i,remaining,env.time,env.departed[i],cruise)
            else:a[i]=3 if tick-delay<fast else 2 if tick-delay<fast+medium else cruise
            assert mask[i,a[i]]
        return a

class WithoutCohortPolicy(Policy):
    problem_class=PairProblem
