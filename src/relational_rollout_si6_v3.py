"""Capacity-aware proposal marginal for larger fleets; exact acceptance unchanged."""
import numpy as np
from relational_rollout_si6_v2 import RestrictedRollout as Previous,Policy as PreviousPolicy

def eta(size):
    size=np.asarray(size)
    return np.where(size>1,(.4+np.maximum(0,size-2)*.5)/np.maximum(1,size),0.)

class RestrictedRollout(Previous):
    def ranked_moves(self,best,knowledge):
        if not knowledge:return super().ranked_moves(best,False)
        selected=np.stack([self.traces[i][j][0] for i,j in enumerate(best)],axis=1)
        moves=[];ids=np.arange(len(best))
        for i,options in enumerate(self.traces):
            x=np.stack([t[0] for t in options]);value=np.array([t[1] for t in options])
            same=(x[:,:,0,None]==selected[None,:,:,0])&(x[:,:,1,None]==selected[None,:,:,1])&(x[:,:,2,None]==selected[None,:,:,2])&(x[:,:,0,None]>=0)
            same[:,:,i]=False
            rank=np.sum(same[:,:,:i],axis=-1)
            other_rank=np.cumsum(same,axis=-1)-1+(ids>i)[None,None,:]
            mates=same&(other_rank//self.env.cap==rank[:,:,None]//self.env.cap)
            count=mates.sum(-1);added=eta(count+1);existing=eta(count)
            joint=np.minimum(x[:,:,4],np.where(mates,selected[None,:,:,4],np.inf).min(-1))
            own=added*x[:,:,5]*np.minimum(x[:,:,3],joint)/np.maximum(x[:,:,3],1e-12)
            others=np.sum(mates*selected[None,:,:,5]*np.minimum(selected[None,:,:,3],joint[:,:,None])/np.maximum(selected[None,:,:,3],1e-12),axis=-1)
            marginal=own+(added-existing)*others
            value=value+np.sum(marginal,axis=-1)
            # This marginal is still a proposal surrogate (removing a truck
            # can reorder later cap chunks). Full rollout decides acceptance.
            delta=value-value[best[i]]
            moves.extend((float(delta[j]),i,j) for j in range(len(options)) if j!=best[i])
        return sorted(moves,key=lambda x:(-x[0],x[1],x[2]))

class Policy(PreviousPolicy):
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
