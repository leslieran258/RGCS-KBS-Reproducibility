"""Adaptive deadline and public-clock incumbent profiles; unchanged SI physics.

The new profiles are available to BOTH knowledge-guided and central controls.
This fixes the pulse-only portfolio's inability to slow down late in a trip.
"""
import numpy as np
from physical_fuel import fuel_components
from relational_rollout_si6_fast import RestrictedRollout as Previous,Policy as BasePolicy

def adaptive(env,i,remaining,now,departed,mode):
    allowed=[a for a in [1,2,3] if env.speeds[a]<=getattr(env,'max_speed_kmh',np.full(env.n,100.))[i]]
    assert allowed
    # Match the disclosed rule's float32 observation arithmetic exactly.
    km=np.float32(remaining/1200)*1200;slack=np.float32((env.requests[i]['deadline_min']-now)/1440)*1440
    delay=(-now)%40 if mode==5 and env.waiting_cost==0 else 0
    if not departed and delay>0 and slack>=km+delay:return 0
    feasible=[a for a in allowed if km*60/env.speeds[a]<=slack]
    return min(feasible) if feasible else allowed[-1]

class RestrictedRollout(Previous):
    def __init__(self,env):
        super().__init__(env)
        for k,i in enumerate(self.ids):
            for mode in [4,5]:
                for delay in ([0] if env.departed[i] else [0,1,2,3]):
                    option=(mode,delay,0,0);self.options[k].append(option);self.traces[k].append(self.trace(i,*option))
    def trace(self,i,cruise,delay,fast,medium):
        if cruise<4:return super().trace(i,cruise,delay,fast,medium)
        env=self.env;r=env.requests[i];route=r['route_arcs'];idx=int(env.index[i]);offset=float(env.offset[i]);remaining=sum(env.length[a] for a in route[idx:])-offset
        mass=getattr(env,'tare_kg',np.full(env.n,45000.))[i]+r['load_kg'];units={a:fuel_components(1.,env.speeds[a],mass,getattr(env,'drag_multiplier',1.),getattr(env,'rolling_multiplier',1.)) for a in [1,2,3]}
        result=np.zeros((self.T,6));result[:,0]=-1;cost=0.;completed=False;departed=bool(env.departed[i])
        for tick in range(self.T):
            if completed:break
            now=env.time+tick*10;a=0 if tick<delay else adaptive(env,i,remaining,now,departed,cruise)
            if not a:cost+=10*env.waiting_cost;continue
            departed=True;speed=env.speeds[a];unit=units[a];travel=min(speed/6,remaining);arc_remaining=env.length[route[idx]]-offset
            result[tick]=[route[idx],round(offset,5),speed,travel,arc_remaining,unit['drag_l']*travel*env.fuel_cost_per_l]
            cost+=sum(unit.values())*travel*env.fuel_cost_per_l;offset+=travel;remaining-=travel
            while idx<len(route) and offset>=env.length[route[idx]]-1e-8:offset-=env.length[route[idx]];idx+=1
            if idx==len(route):cost+=.5*max(0.,now+travel/speed*60-r['deadline_min']);completed=True
        return result,(200. if completed else -100.)-cost
    def optimize(self,knowledge=True,budget=512):
        # Both controls receive the exact same adaptive-rule incumbents.
        if not self.ids:return [],0.
        best=self.solo();value=self.score(best)
        for mode in [4,5]:
            candidate=[opts.index((mode,0,0,0)) for opts in self.options];score=self.score(candidate)
            if score>value+1e-9:best,value=candidate,score
        for speed in [60.,80.,100.]:
            candidate=[min([j for j,o in enumerate(opts) if o[0]<4],key=lambda j:abs(self.env.speeds[opts[j][0]]-speed)+1000*(opts[j][1]+opts[j][2]+opts[j][3])) for opts in self.options]
            score=self.score(candidate)
            if score>value+1e-9:best,value=candidate,score
        for _,i,j in self.ranked_moves(best,knowledge):
            if self.evaluations>=budget//2:break
            candidate=best.copy();candidate[i]=j;score=self.score(candidate)
            if score>value+1e-9:best,value=candidate,score
        for i,j in self.pairs(knowledge):
            for option in sorted(set(self.options[i])&set(self.options[j])):
                if self.evaluations>=budget:return best,value
                candidate=best.copy();candidate[i]=self.options[i].index(option);candidate[j]=self.options[j].index(option);score=self.score(candidate)
                if score>value+1e-9:best,value=candidate,score
        for _,i,j in self.ranked_moves(best,knowledge):
            if self.evaluations>=budget:return best,value
            candidate=best.copy();candidate[i]=j;score=self.score(candidate)
            if score>value+1e-9:best,value=candidate,score
        return best,value

class Policy(BasePolicy):
    problem_class=RestrictedRollout
    def action(self,env):
        known={i for i,r in enumerate(env.requests) if r['release_min']<=env.time}
        if known!=self.known or not self.plan:
            problem=self.problem_class(env);indices,value=problem.optimize(self.kind=='relation_rollout',self.budget)
            self.plan={i:(problem.options[k][j],env.time) for k,(i,j) in enumerate(zip(problem.ids,indices))};self.known=known
            self.logs.append(dict(time=env.time,observed_active=len(problem.ids),candidate_evaluations=problem.evaluations,predicted_remaining_reward=value))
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

# This is a proposal-knowledge control, not a different objective or profile
# space. The reused stage surrogate never enters the exact acceptance score.
from planning_relation_ablation import Problem as StageSurrogate
class StageProblem(RestrictedRollout):
    def __init__(self,env):super().__init__(env);self.mode='stage'
    adjacency=StageSurrogate.adjacency
    ranked_moves=StageSurrogate.ranked_moves
    def pairs(self,knowledge):
        ad=self.adjacency();return [(i,j) for i,j in super().pairs(knowledge) if ad[i,j]]
class StagePolicy(Policy):
    problem_class=StageProblem
