"""Observed-only route rollout optimization; planning, NOT a neural policy.

Exact constant-speed/delayed-departure restricted rollouts, no global bound.
SI-1 transition, fuel, reward, network, and historical models stay unchanged.
"""
import itertools
import numpy as np
from physical_fuel import fuel_components

class RestrictedRollout:
    def __init__(self,env):
        self.env=env
        self.ids=[i for i,r in enumerate(env.requests) if not env.completed[i] and r['release_min']<=env.time]
        self.T=int(np.ceil((env.horizon-env.time)/10));self.options=[];self.traces=[]
        mask=env.action_mask()
        for i in self.ids:
            options=[(int(a),d) for a in np.flatnonzero(mask[i]) if a>0 for d in ([0] if env.departed[i] else [0,1,2,3])]
            self.options.append(options);self.traces.append([self.trace(i,a,d) for a,d in options])
        self.cache={};self.evaluations=0

    def trace(self,i,a,delay):
        env=self.env;r=env.requests[i];route=r['route_arcs'];idx=int(env.index[i]);offset=float(env.offset[i])
        speed=float(env.speeds[a]);remaining=sum(env.length[x] for x in route[idx:])-offset
        mass=getattr(env,'tare_kg',np.full(env.n,45000.))[i]+r['load_kg']
        unit=fuel_components(1.,speed,mass,getattr(env,'drag_multiplier',1.),getattr(env,'rolling_multiplier',1.))
        # Columns: arc, rounded pre-step offset, speed, travel, arc remaining, drag cost.
        result=np.zeros((self.T,6));result[:,0]=-1;cost=0.;completed=False
        for t in range(self.T):
            if t<delay:cost+=10*env.waiting_cost;continue
            if completed:break
            travel=min(speed/6,remaining);arc_rem=env.length[route[idx]]-offset
            result[t]=[route[idx],round(offset,5),speed,travel,arc_rem,unit['drag_l']*travel*env.fuel_cost_per_l]
            cost+=sum(unit.values())*travel*env.fuel_cost_per_l
            offset+=travel;remaining-=travel
            while idx<len(route) and offset>=env.length[route[idx]]-1e-8:
                offset-=env.length[route[idx]];idx+=1
            if idx==len(route):
                arrival=env.time+t*10+travel/speed*60
                cost+=.5*max(0.,arrival-r['deadline_min']);completed=True
        return result,(200. if completed else -100.)-cost

    def score(self,plan):
        key=tuple(int(x) for x in plan)
        if key in self.cache:return self.cache[key]
        self.evaluations+=1
        if not self.ids:self.cache[key]=0.;return 0.
        traces=[self.traces[i][j] for i,j in enumerate(key)]
        x=np.stack([t[0] for t in traces],axis=1);n=len(key)
        same=(x[:,:,0,None]==x[:,None,:,0])&(x[:,:,1,None]==x[:,None,:,1])&(x[:,:,2,None]==x[:,None,:,2])&(x[:,:,0,None]>=0)
        # Preserve ascending vehicle order and simulator platoon-cap partition.
        ranks=(same*np.tril(np.ones((n,n)),k=-1)[None]).sum(-1).astype(int)
        chunk=ranks//self.env.cap
        members=same&(chunk[:,:,None]==chunk[:,None,:]);sizes=members.sum(-1)
        minimum=np.where(members,x[:,None,:,4],np.inf).min(-1)
        eta=np.where(sizes>1,(.4+np.maximum(0,sizes-2)*.5)/np.maximum(1,sizes),0.)
        fraction=np.minimum(x[:,:,3],minimum)/np.maximum(x[:,:,3],1e-12)
        saving=np.sum(x[:,:,5]*eta*fraction)
        value=float(sum(t[1] for t in traces)+saving);self.cache[key]=value;return value

    def solo(self):return [int(np.argmax([x[1] for x in t])) for t in self.traces]

    def pairs(self,knowledge):
        pairs=list(itertools.combinations(range(len(self.ids)),2))
        if not knowledge:return pairs
        weights=[]
        for i,j in pairs:
            a,b=self.ids[i],self.ids[j]
            ra=self.env.requests[a]['route_arcs'][self.env.index[a]:]
            rb=self.env.requests[b]['route_arcs'][self.env.index[b]:]
            common=sum(self.env.length[k] for k in set(ra)&set(rb))
            proximity=1/(1+abs(self.env.offset[a]-self.env.offset[b])) if ra[0]==rb[0] else .01
            weights.append((common*proximity,i,j))
        return [(i,j) for weight,i,j in sorted(weights,key=lambda x:(-x[0],x[1],x[2])) if weight>0]

    def optimize(self,knowledge=True,budget=256):
        if not self.ids:return [],0.
        best=self.solo();score=self.score(best)
        # Common seed portfolio available to BOTH planner variants.
        for speed in [60.,80.,100.]:
            plan=[min(range(len(opts)),key=lambda j:abs(self.env.speeds[opts[j][0]]-speed)+1000*opts[j][1]) for opts in self.options]
            value=self.score(plan)
            if value>score+1e-9:best,score=plan,value
        # Give joint moves priority before single-coordinate polishing.
        for i,j in self.pairs(knowledge):
            common=sorted(set(self.options[i])&set(self.options[j]))
            for option in common:
                if self.evaluations>=budget:return best,score
                plan=best.copy();plan[i]=self.options[i].index(option);plan[j]=self.options[j].index(option)
                value=self.score(plan)
                if value>score+1e-9:best,score=plan,value
        for _ in range(2):
            changed=False
            for i,opts in enumerate(self.options):
                for j in range(len(opts)):
                    if self.evaluations>=budget:return best,score
                    plan=best.copy();plan[i]=j;value=self.score(plan)
                    if value>score+1e-9:best,score=plan,value;changed=True
            if not changed:break
        return best,score

class Policy:
    def __init__(self,kind,budget=256):
        assert kind in ['relation_rollout','central_rollout','solo_cost']
        self.kind=kind;self.budget=budget;self.plan={};self.known=set();self.logs=[]
    def action(self,env):
        known={i for i,r in enumerate(env.requests) if r['release_min']<=env.time}
        if known!=self.known or not self.plan:
            problem=RestrictedRollout(env)
            indices,value=(problem.solo(),None) if self.kind=='solo_cost' else problem.optimize(self.kind=='relation_rollout',self.budget)
            self.plan={i:(problem.options[k][j][0],env.time+10*problem.options[k][j][1]) for k,(i,j) in enumerate(zip(problem.ids,indices))}
            self.known=known
            self.logs.append(dict(time=env.time,observed_active=len(problem.ids),candidate_evaluations=problem.evaluations,predicted_remaining_reward=value))
        actions=np.zeros(env.n,dtype=int);mask=env.action_mask()
        for i,(a,departure) in self.plan.items():
            if env.completed[i]:continue
            actions[i]=0 if not env.departed[i] and env.time<departure else a
            assert mask[i,actions[i]],(i,actions[i])
        return actions
