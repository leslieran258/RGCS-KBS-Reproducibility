"""Search-ranking knowledge ablations, not neural graph ablations.

All variants use the identical profiles, full physical acceptance score and
512-query budget. Knowledge changes proposals only, not feasible actions.
"""
import itertools
import numpy as np
from relational_rollout_si6_fast import RestrictedRollout as Full,Policy as BasePolicy
from relational_rollout_si6_v3 import eta

class Problem(Full):
    def __init__(self,env,mode):super().__init__(env);self.mode=mode
    def adjacency(self):
        n=len(self.ids);ad=np.zeros((n,n),dtype=bool)
        for i,j in itertools.combinations(range(n),2):
            a,b=self.ids[i],self.ids[j];env=self.env
            ra=env.requests[a]['route_arcs'][env.index[a]:];rb=env.requests[b]['route_arcs'][env.index[b]:]
            same=bool(ra and rb and ra[0]==rb[0]);gap=abs(env.offset[a]-env.offset[b])
            terminal=not env.departed[a] and not env.departed[b] and env.requests[a]['origin']==env.requests[b]['origin']
            allowed=(same and gap<=20) if self.mode=='distance' else terminal or (same and gap<=40)
            ad[i,j]=ad[j,i]=allowed
        return ad
    def pairs(self,knowledge):
        if self.mode in ['none','full']:return super().pairs(knowledge)
        ad=self.adjacency()
        return [(i,j) for i,j in super().pairs(True) if ad[i,j]]
    def ranked_moves(self,best,knowledge):
        if self.mode in ['none','full']:return super().ranked_moves(best,knowledge)
        selected=np.stack([self.traces[i][j][0] for i,j in enumerate(best)],axis=1)
        moves=[];ids=np.arange(len(best));ad=self.adjacency()
        for i,options in enumerate(self.traces):
            x=np.stack([t[0] for t in options]);value=np.array([t[1] for t in options])
            same=(x[:,:,0,None]==selected[None,:,:,0])&(x[:,:,1,None]==selected[None,:,:,1])&(x[:,:,2,None]==selected[None,:,:,2])&(x[:,:,0,None]>=0)
            same[:,:,i]=False
            rank=np.sum(same[:,:,:i],axis=-1);other_rank=np.cumsum(same,axis=-1)-1+(ids>i)[None,None,:]
            mates=same&(other_rank//self.env.cap==rank[:,:,None]//self.env.cap)
            # Cap ranks remain physical; only scored proposal-neighbor evidence
            # is filtered. This is explicitly an approximate ranking surrogate.
            mates=mates&ad[i][None,None,:]
            count=mates.sum(-1);added=eta(count+1);existing=eta(count)
            joint=np.minimum(x[:,:,4],np.where(mates,selected[None,:,:,4],np.inf).min(-1))
            own=added*x[:,:,5]*np.minimum(x[:,:,3],joint)/np.maximum(x[:,:,3],1e-12)
            others=np.sum(mates*selected[None,:,:,5]*np.minimum(selected[None,:,:,3],joint[:,:,None])/np.maximum(selected[None,:,:,3],1e-12),axis=-1)
            value=value+np.sum(own+(added-existing)*others,axis=-1);delta=value-value[best[i]]
            moves.extend((float(delta[j]),i,j) for j in range(len(options)) if j!=best[i])
        return sorted(moves,key=lambda x:(-x[0],x[1],x[2]))

class Policy(BasePolicy):
    def __init__(self,mode,budget=512):super().__init__('relation_rollout',budget);self.mode=mode
    def action(self,env):
        known={i for i,r in enumerate(env.requests) if r['release_min']<=env.time}
        if known!=self.known or not self.plan:
            problem=Problem(env,self.mode);indices,value=problem.optimize(self.mode!='none',self.budget)
            self.plan={i:(problem.options[k][j],env.time) for k,(i,j) in enumerate(zip(problem.ids,indices))};self.known=known
            self.logs.append(dict(time=env.time,observed_active=len(problem.ids),candidate_evaluations=problem.evaluations,predicted_remaining_reward=value,knowledge=self.mode))
        actions=np.zeros(env.n,dtype=int);mask=env.action_mask()
        for i,(option,start) in self.plan.items():
            if env.completed[i]:continue
            cruise,delay,fast,medium=option;t=int(round((env.time-start)/10))
            actions[i]=0 if t<delay else 3 if t-delay<fast else 2 if t-delay<fast+medium else cruise
            assert mask[i,actions[i]]
        return actions
