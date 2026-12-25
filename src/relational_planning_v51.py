"""V5.1: exact cost-aware incumbent semantics; V5 search itself unchanged.

The batch rule explicitly tests slack < remaining before its speed feasibility
branch. V4's mode5 incorrectly performed that branch unconditionally, which
differs at float32 boundary values. The corrected trace also recomputes route
remaining distance from index/offset each tick, just as physical observation.
"""
import numpy as np
from physical_fuel import fuel_components
from relational_planning_v4 import RestrictedRollout as V4Problem
from relational_planning_v5 import RestrictedRollout as V5Problem,Policy as V5Policy
from learning_development_rules import choose

def batch_action(env,i,remaining,now,departed):
    allowed=[a for a in [1,2,3] if env.speeds[a]<=getattr(env,'max_speed_kmh',np.full(env.n,100.))[i]]
    assert allowed and 1 in allowed
    km=np.float32(remaining/1200)*1200;slack=np.float32((env.requests[i]['deadline_min']-now)/1440)*1440
    period=40 if env.waiting_cost==0 else 0;delay=(-now)%period if period else 0
    if not departed and delay>0 and slack>=km+delay:return 0
    if slack<km:
        feasible=[a for a in allowed if km*60/env.speeds[a]<=slack]
        return min(feasible) if feasible else allowed[-1]
    return 1

class ProfileProblem(V4Problem):
    def trace(self,i,cruise,delay,fast,medium):
        if cruise!=5:return super().trace(i,cruise,delay,fast,medium)
        env=self.env;r=env.requests[i];route=r['route_arcs'];idx=int(env.index[i]);offset=float(env.offset[i]);mass=getattr(env,'tare_kg',np.full(env.n,45000.))[i]+r['load_kg']
        units={a:fuel_components(1.,env.speeds[a],mass,getattr(env,'drag_multiplier',1.),getattr(env,'rolling_multiplier',1.)) for a in [1,2,3]}
        result=np.zeros((self.T,6));result[:,0]=-1;cost=0.;completed=False;departed=bool(env.departed[i])
        for tick in range(self.T):
            if completed:break
            now=env.time+tick*10;remaining=sum(env.length[x] for x in route[idx:])-offset
            a=0 if tick<delay else batch_action(env,i,remaining,now,departed)
            if not a:cost+=10*env.waiting_cost;continue
            departed=True;speed=env.speeds[a];unit=units[a];travel=min(speed/6,remaining);arc_remaining=env.length[route[idx]]-offset
            result[tick]=[route[idx],round(offset,5),speed,travel,arc_remaining,unit['drag_l']*travel*env.fuel_cost_per_l]
            cost+=sum(unit.values())*travel*env.fuel_cost_per_l;offset+=travel
            while idx<len(route) and offset>=env.length[route[idx]]-1e-8:offset-=env.length[route[idx]];idx+=1
            if idx==len(route):cost+=.5*max(0.,now+travel/speed*60-r['deadline_min']);completed=True
        return result,(200. if completed else -100.)-cost

class RestrictedRollout(ProfileProblem,V5Problem):
    pass

class Policy(V5Policy):
    problem_class=RestrictedRollout
    def action(self,env):
        a=super().action(env)
        if len({i for i,r in enumerate(env.requests) if r['release_min']<=env.time})<env.n:return a
        baseline=None
        for i,(option,start) in self.plan.items():
            if env.completed[i] or option[0]!=5 or int(round((env.time-start)/10))<option[1]:continue
            if baseline is None:baseline=choose(env,'cost_aware_batch',np.random.default_rng(0))
            a[i]=baseline[i]
        assert all(env.action_mask()[i,a[i]] for i in range(env.n))
        return a

class WithoutCohortPolicy(Policy):
    problem_class=ProfileProblem
