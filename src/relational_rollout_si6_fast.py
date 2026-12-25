"""Exact sorted-group acceleration; no candidate/search/information changes."""
import numpy as np
from relational_rollout_si6_v3 import RestrictedRollout as Reference,Policy as ReferencePolicy

class RestrictedRollout(Reference):
    def score(self,plan):
        key=tuple(int(x) for x in plan)
        if key in self.cache:return self.cache[key]
        self.evaluations+=1
        if not self.ids:self.cache[key]=0.;return 0.
        traces=[self.traces[i][j] for i,j in enumerate(key)];x=np.stack([t[0] for t in traces],axis=1)
        n=len(key);flat=x.reshape(-1,6);active=np.flatnonzero(flat[:,0]>=0)
        savings=np.zeros(len(flat))
        if len(active):
            values=flat[active];time=active//n;vehicle=active%n
            order=np.lexsort((vehicle,values[:,2],values[:,1],values[:,0],time))
            idx=active[order];values=values[order];time=time[order]
            starts=np.ones(len(idx),dtype=bool)
            starts[1:]=(time[1:]!=time[:-1])|np.any(values[1:,:3]!=values[:-1,:3],axis=1)
            position=np.arange(len(idx));rank=position-np.maximum.accumulate(np.where(starts,position,0))
            chunks=np.flatnonzero(starts|(rank%self.env.cap==0))
            sizes=np.diff(np.append(chunks,len(idx)))
            eta=np.where(sizes>1,(.4+np.maximum(0,sizes-2)*.5)/np.maximum(1,sizes),0.)
            minimum=np.minimum.reduceat(values[:,4],chunks)
            contribution=values[:,5]*np.repeat(eta,sizes)*np.minimum(values[:,3],np.repeat(minimum,sizes))/np.maximum(values[:,3],1e-12)
            # Original-order sum preserves the reference floating-point order.
            savings[idx]=contribution
        value=float(sum(t[1] for t in traces)+np.sum(savings));self.cache[key]=value;return value

class Policy(ReferencePolicy):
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
