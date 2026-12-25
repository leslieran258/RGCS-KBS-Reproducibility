"""Rolling ten-minute RGCS, warm residual incumbent, active-only exact acceptance.

Stage/distance/full change proposal evidence only. No-cohort retains the same
portfolio and event query cap. All accepted moves use full capped fuel scoring.
"""
import itertools, time
import numpy as np
from online_core import (VisibleState, adaptive_action, residual, profile_action)
from physical_fuel import fuel_components
from relational_rollout_si6_fast import RestrictedRollout as ExactProblem
from planning_relation_ablation import Problem as RelationSurrogate

REFERENCE = (5, 0, 0, 0)

class Problem(ExactProblem):
    adjacency = RelationSurrogate.adjacency
    def ranked_moves(self, best, knowledge):
        if self.mode in ('none','full'):
            return ExactProblem.ranked_moves(self,best,knowledge)
        return RelationSurrogate.ranked_moves(self,best,knowledge)

    def __init__(self, view, mode='stage', warm=None):
        assert isinstance(view, VisibleState), 'Only detached active snapshots accepted'
        self.mode = mode
        super().__init__(view)
        for k,i in enumerate(self.ids):
            for cruise in (4,5):
                for delay in ([0] if view.departed[i] else [0,1,2,3]):
                    self.add_option(k, (cruise,delay,0,0))
        self.incumbent = []
        self.repairs = []
        for k,i in enumerate(self.ids):
            gid = view.global_ids[i]
            option = REFERENCE
            if warm and gid in warm:
                old, start = warm[gid]
                elapsed = int(round((view.time-start)/10))
                assert elapsed >= 0
                candidate = residual(old, elapsed)
                if self.valid(i, candidate): option = candidate
                else: self.repairs.append(gid)
            self.incumbent.append(self.add_option(k, option))
        self.group_surrogates = 0
        self.group_count = 0

    def valid(self, i, option):
        c,d,f,m = option
        allowed = self.env.action_mask()[i]
        return (c in (1,2,3,4,5) and min(d,f,m)>=0 and
                (not self.env.departed[i] or d==0) and
                (c>=4 or allowed[c]) and (not f or allowed[3]) and
                (not m or allowed[2]))

    def add_option(self, k, option):
        option = tuple(map(int, option))
        if option not in self.options[k]:
            self.options[k].append(option)
            self.traces[k].append(self.trace(self.ids[k], *option))
        return self.options[k].index(option)

    def trace(self, i, cruise, delay, fast, medium):
        # Recompute remaining from route/index/offset each tick, as physical step.
        env=self.env; r=env.requests[i]; route=r['route_arcs']
        idx=int(env.index[i]); offset=float(env.offset[i]); departed=bool(env.departed[i])
        mass=env.tare_kg[i]+r['load_kg']
        units={a:fuel_components(1.,env.speeds[a],mass,env.drag_multiplier,
                                 env.rolling_multiplier) for a in (1,2,3)}
        result=np.zeros((self.T,6)); result[:,0]=-1
        cost=0.; completed=False
        for tick in range(self.T):
            if completed: break
            now=env.time+tick*10
            remaining=sum(env.length[x] for x in route[idx:])-offset
            if tick<delay: a=0
            elif cruise>=4: a=adaptive_action(env,i,remaining,now,departed,cruise)
            else: a=3 if tick-delay<fast else 2 if tick-delay<fast+medium else cruise
            if not a:
                assert not departed
                cost+=10*env.waiting_cost
                continue
            departed=True; speed=env.speeds[a]; unit=units[a]
            travel=min(speed/6,remaining); arc_remaining=env.length[route[idx]]-offset
            result[tick]=[route[idx],round(offset,5),speed,travel,arc_remaining,
                          unit['drag_l']*travel*env.fuel_cost_per_l]
            cost+=sum(unit.values())*travel*env.fuel_cost_per_l; offset+=travel
            while idx<len(route) and offset>=env.length[route[idx]]-1e-8:
                offset-=env.length[route[idx]]; idx+=1
            if idx==len(route):
                cost+=.5*max(0.,now+travel/speed*60-r['deadline_min'])
                completed=True
        return result,(200. if completed else -100.)-cost

    def pairs(self, knowledge=True):
        pairs=super().pairs(knowledge)
        if self.mode in ('full','none'): return pairs
        ad=self.adjacency()
        return [(i,j) for i,j in pairs if ad[i,j]]

    def local_value(self, traces):
        self.group_surrogates+=1
        x=np.stack([t[0] for t in traces],axis=1); n=len(traces)
        same=(x[:,:,0,None]==x[:,None,:,0])&(x[:,:,1,None]==x[:,None,:,1])&(x[:,:,2,None]==x[:,None,:,2])&(x[:,:,0,None]>=0)
        ranks=(same*np.tril(np.ones((n,n)),k=-1)[None]).sum(-1).astype(int)
        chunk=ranks//self.env.cap
        members=same&(chunk[:,:,None]==chunk[:,None,:]); sizes=members.sum(-1)
        minimum=np.where(members,x[:,None,:,4],np.inf).min(-1)
        eta=np.where(sizes>1,(.4+np.maximum(0,sizes-2)*.5)/np.maximum(1,sizes),0.)
        return float(sum(t[1] for t in traces)+np.sum(x[:,:,5]*eta*np.minimum(x[:,:,3],minimum)/np.maximum(x[:,:,3],1e-12)))

    def pair_potential(self, traces, outside):
        if not outside: return 0.
        x=np.stack([t[0] for t in traces],axis=1); y=np.stack([t[0] for t in outside],axis=1)
        same=(x[:,:,0,None]==y[:,None,:,0])&(x[:,:,1,None]==y[:,None,:,1])&(x[:,:,2,None]==y[:,None,:,2])&(x[:,:,0,None]>=0)
        joint=np.minimum(x[:,:,4,None],y[:,None,:,4])
        own=x[:,:,5,None]*np.minimum(x[:,:,3,None],joint)/np.maximum(x[:,:,3,None],1e-12)
        other=y[:,None,:,5]*np.minimum(y[:,None,:,3],joint)/np.maximum(y[:,None,:,3],1e-12)
        return float(.4/len(traces)*np.sum(same*(own+other)))

    def cohorts(self, best):
        # Rebuild at every tick. Current buckets AND future incumbent trace chunks.
        groups=set()
        x=np.stack([self.traces[i][j][0] for i,j in enumerate(best)],axis=1)
        states=[[(self.env.requests[i]['route_arcs'][self.env.index[i]],
                  round(float(self.env.offset[i]),5)) for i in self.ids]]
        states += [[tuple(v[:3]) if v[0]>=0 else None for v in tick] for tick in x]
        for state in states:
            buckets={}
            for i,key in enumerate(state):
                if key is not None: buckets.setdefault(key,[]).append(i)
            for group in buckets.values():
                if 2<=len(group)<=12: groups.add(tuple(group))
                for start in range(0,len(group),self.env.cap):
                    chunk=tuple(group[start:start+self.env.cap])
                    if 2<=len(chunk)<=12: groups.add(chunk)
        if self.mode in ('distance','stage'):
            ad=self.adjacency()
            groups={g for g in groups if all(ad[i,j] for i,j in itertools.combinations(g,2))}
        return sorted(groups,key=lambda g:(-len(g),g))

    def optimize_online(self, budget=48, cohorts=True):
        assert budget>=8
        best=self.incumbent.copy(); value=self.score(best)
        initial=value; accepted=[value]
        def attempt(candidate, limit):
            nonlocal best,value
            if tuple(candidate) not in self.cache and self.evaluations>=limit: return False
            score=self.score(candidate)
            if score>value+1e-9:
                best,value=candidate.copy(),score; accepted.append(value)
            return True
        # Warm incumbent is already jointly reevaluated, including new requests.
        for candidate in [self.solo()] + [[opts.index((c,0,0,0)) for opts in self.options] for c in (4,5,1,2,3)]:
            attempt(candidate,budget)
        preliminary = max(8,budget//2) if cohorts else budget
        for _,i,j in self.ranked_moves(best,True):
            if self.evaluations>=max(8,preliminary//2): break
            candidate=best.copy();candidate[i]=j;attempt(candidate,preliminary)
        for i,j in self.pairs(True):
            if self.evaluations>=preliminary: break
            for option in sorted(set(self.options[i])&set(self.options[j])):
                if self.evaluations>=preliminary: break
                candidate=best.copy()
                candidate[i]=self.options[i].index(option);candidate[j]=self.options[j].index(option)
                attempt(candidate,preliminary)
        if cohorts:
            selected=[self.traces[i][j] for i,j in enumerate(best)]; moves=[]
            groups=self.cohorts(best);self.group_count=len(groups)
            for group in groups:
                outside=[t for i,t in enumerate(selected) if i not in group]
                baseline=[selected[i] for i in group]
                reference=self.local_value(baseline)+self.pair_potential(baseline,outside)
                common=set.intersection(*(set(self.options[i]) for i in group))
                for option in sorted(common):
                    indices=tuple(self.options[i].index(option) for i in group)
                    if all(best[i]==j for i,j in zip(group,indices)):continue
                    traces=[self.traces[i][j] for i,j in zip(group,indices)]
                    delta=self.local_value(traces)+self.pair_potential(traces,outside)-reference
                    moves.append((delta,group,indices))
            for _,group,indices in sorted(moves,key=lambda m:(-m[0],m[1],m[2])):
                if self.evaluations>=budget:break
                candidate=best.copy()
                for i,j in zip(group,indices):candidate[i]=j
                attempt(candidate,budget)
        # Use any unspent quota for singleton polishing, same physical test.
        for _,i,j in self.ranked_moves(best,True):
            if self.evaluations>=budget:break
            candidate=best.copy();candidate[i]=j;attempt(candidate,budget)
        assert self.evaluations<=budget and value>=initial-1e-8
        return best,value,initial,accepted

class OnlinePolicy:
    def __init__(self, mode='stage', budget=48, cohorts=True, episode_budget=None):
        self.mode=mode;self.budget=budget;self.cohorts=cohorts
        self.episode_budget=episode_budget;self.total_queries=0
        self.plan={};self.seen=set();self.logs=[];self.last_problem=None

    def action(self, view):
        assert isinstance(view,VisibleState)
        if not view.n:
            self.plan={};self.last_problem=None
            return {}
        start=time.perf_counter()
        problem=Problem(view,self.mode,self.plan)
        available=self.budget if self.episode_budget is None else min(self.budget,self.episode_budget-self.total_queries)
        if available>=8:
            indices,value,initial,accepted=problem.optimize_online(available,self.cohorts)
        else:
            # Episode quota exhausted: carry residual incumbent, no search query.
            indices=problem.incumbent;value=initial=None;accepted=[]
        self.total_queries+=problem.evaluations
        self.plan={view.global_ids[k]:(problem.options[k][j],view.time)
                   for k,j in enumerate(indices)}
        actions={gid:profile_action(view,k,self.plan[gid][0])
                 for k,gid in enumerate(view.global_ids)}
        assert all(view.action_mask()[k,actions[gid]] for k,gid in enumerate(view.global_ids))
        new=sorted(set(view.global_ids)-self.seen);self.seen.update(view.global_ids)
        self.logs.append(dict(time=view.time,active_ids=list(view.global_ids),new_ids=new,
             full_queries=problem.evaluations,total_full_queries=self.total_queries,
             group_surrogate_calls=problem.group_surrogates,groups=problem.group_count,
             incumbent_score=initial,chosen_score=value,accepted_scores=accepted,
             repaired_ids=problem.repairs,planning_seconds=time.perf_counter()-start,
             chosen_options={str(g):list(o) for g,(o,_) in self.plan.items()},
             snapshot=view.record()))
        self.last_problem=problem
        return actions
