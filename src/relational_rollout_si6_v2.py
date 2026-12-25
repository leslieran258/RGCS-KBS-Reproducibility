"""Pulse-then-cruise route rollout; enables discrete catch-up and speed matching."""
import numpy as np
from physical_fuel import fuel_components
from relational_rollout_si6 import RestrictedRollout as Base,Policy as BasePolicy

class RestrictedRollout(Base):
    def __init__(self,env):
        self.env=env;self.ids=[i for i,r in enumerate(env.requests) if not env.completed[i] and r['release_min']<=env.time]
        self.T=int(np.ceil((env.horizon-env.time)/10));self.options=[];self.traces=[]
        mask=env.action_mask()
        for i in self.ids:
            allowed=[int(a) for a in np.flatnonzero(mask[i]) if a>0]
            options=[(a,d,0,0) for a in allowed for d in ([0] if env.departed[i] else [0,1,2,3])]
            for cruise in allowed:
                for fast in range(5):
                    for medium in range(4):
                        if fast+medium==0 or fast and (3 not in allowed or cruise>=3) or medium and (2 not in allowed or cruise>=2):continue
                        options.append((cruise,0,fast,medium))
            self.options.append(options);self.traces.append([self.trace(i,*option) for option in options])
        self.cache={};self.evaluations=0

    def trace(self,i,cruise,delay,fast,medium):
        env=self.env;r=env.requests[i];route=r['route_arcs'];idx=int(env.index[i]);offset=float(env.offset[i])
        remaining=sum(env.length[x] for x in route[idx:])-offset
        mass=getattr(env,'tare_kg',np.full(env.n,45000.))[i]+r['load_kg']
        units={a:fuel_components(1.,env.speeds[a],mass,getattr(env,'drag_multiplier',1.),getattr(env,'rolling_multiplier',1.)) for a in [1,2,3]}
        result=np.zeros((self.T,6));result[:,0]=-1;cost=0.;completed=False
        for t in range(self.T):
            if t<delay:cost+=10*env.waiting_cost;continue
            if completed:break
            a=3 if t-delay<fast else 2 if t-delay<fast+medium else cruise
            speed=env.speeds[a];unit=units[a];travel=min(speed/6,remaining);arc_rem=env.length[route[idx]]-offset
            result[t]=[route[idx],round(offset,5),speed,travel,arc_rem,unit['drag_l']*travel*env.fuel_cost_per_l]
            cost+=sum(unit.values())*travel*env.fuel_cost_per_l;offset+=travel;remaining-=travel
            while idx<len(route) and offset>=env.length[route[idx]]-1e-8:
                offset-=env.length[route[idx]];idx+=1
            if idx==len(route):
                arrival=env.time+t*10+travel/speed*60;cost+=.5*max(0.,arrival-r['deadline_min']);completed=True
        return result,(200. if completed else -100.)-cost

    def ranked_moves(self,best,knowledge):
        selected=np.stack([self.traces[i][j][0] for i,j in enumerate(best)],axis=1)
        moves=[]
        for i,options in enumerate(self.traces):
            x=np.stack([t[0] for t in options]);value=np.array([t[1] for t in options])
            if knowledge:
                same=(x[:,:,0,None]==selected[None,:,:,0])&(x[:,:,1,None]==selected[None,:,:,1])&(x[:,:,2,None]==selected[None,:,:,2])&(x[:,:,0,None]>=0)
                same[:,:,i]=False
                joint=np.minimum(x[:,:,4,None],selected[None,:,:,4])
                # Two-vehicle drag saving is only a proposal-ranking surrogate;
                # accepted improvements ALWAYS use exact full capped rollouts.
                own=x[:,:,5,None]*np.minimum(x[:,:,3,None],joint)/np.maximum(x[:,:,3,None],1e-12)
                other=selected[None,:,:,5]*np.minimum(selected[None,:,:,3],joint)/np.maximum(selected[None,:,:,3],1e-12)
                value=value+.2*np.sum(same*(own+other),axis=(1,2))
            delta=value-value[best[i]]
            moves.extend((float(delta[j]),i,j) for j in range(len(options)) if j!=best[i])
        return sorted(moves,key=lambda x:(-x[0],x[1],x[2]))

    def optimize(self,knowledge=True,budget=512):
        if not self.ids:return [],0.
        best=self.solo();score=self.score(best)
        for speed in [60.,80.,100.]:
            plan=[min(range(len(opts)),key=lambda j:abs(self.env.speeds[opts[j][0]]-speed)+1000*(opts[j][1]+opts[j][2]+opts[j][3])) for opts in self.options]
            value=self.score(plan)
            if value>score+1e-9:best,score=plan,value
        # Spend at most half budget on singleton catch-up/cruise proposals.
        for _,i,j in self.ranked_moves(best,knowledge):
            if self.evaluations>=budget//2:break
            plan=best.copy();plan[i]=j;value=self.score(plan)
            if value>score+1e-9:best,score=plan,value
        for i,j in self.pairs(knowledge):
            common=sorted(set(self.options[i])&set(self.options[j]))
            for option in common:
                if self.evaluations>=budget:return best,score
                plan=best.copy();plan[i]=self.options[i].index(option);plan[j]=self.options[j].index(option)
                value=self.score(plan)
                if value>score+1e-9:best,score=plan,value
        for _,i,j in self.ranked_moves(best,knowledge):
            if self.evaluations>=budget:return best,score
            plan=best.copy();plan[i]=j;value=self.score(plan)
            if value>score+1e-9:best,score=plan,value
        return best,score

class Policy(BasePolicy):
    def __init__(self,kind,budget=512):super().__init__(kind,budget)
    def action(self,env):
        known={i for i,r in enumerate(env.requests) if r['release_min']<=env.time}
        if known!=self.known or not self.plan:
            problem=RestrictedRollout(env)
            indices,value=(problem.solo(),None) if self.kind=='solo_cost' else problem.optimize(self.kind=='relation_rollout',self.budget)
            self.plan={i:(problem.options[k][j],env.time) for k,(i,j) in enumerate(zip(problem.ids,indices))}
            self.known=known;self.logs.append(dict(time=env.time,observed_active=len(problem.ids),candidate_evaluations=problem.evaluations,predicted_remaining_reward=value))
        actions=np.zeros(env.n,dtype=int);mask=env.action_mask()
        for i,(option,start) in self.plan.items():
            if env.completed[i]:continue
            cruise,delay,fast,medium=option;t=int(round((env.time-start)/10))
            actions[i]=0 if t<delay else 3 if t-delay<fast else 2 if t-delay<fast+medium else cruise
            assert mask[i,actions[i]],(i,actions[i],option)
        return actions
