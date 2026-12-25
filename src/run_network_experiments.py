"""Train and evaluate policies on the supplied Arc network.

Every completed seed writes a checkpoint, logs and held-out instance metrics.
IDQN uses individual operational rewards; VDN and QMIX use their team sum.
"""
import argparse, copy, csv, json, random, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from arc_simulator import ArcSimulator
from final_main_experiments import MLP, DistanceEncoder, FullRelation, QMIX

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
INFO_MODE=None

class InformationActor(nn.Module):
    """Capacity-matched residual global branch; masked control sees zeros."""
    def __init__(self,n,mode):
        super().__init__(); self.n=n; self.mode=mode; self.local=FullRelation(9,4)
        self.global_branch=nn.Sequential(nn.Linear(n*9,128),nn.ReLU(),nn.Linear(128,n*4))
    def forward(self,o,ad,ed):
        global_input=o.flatten(1) if self.mode=='global' else torch.zeros_like(o.flatten(1))
        return self.local(o,ad,ed)+self.global_branch(global_input).reshape(-1,self.n,4)

class Centralized(nn.Module):
    def __init__(self,n):
        super().__init__(); self.n=n; self.net=nn.Sequential(nn.Linear(n*9,128),nn.ReLU(),nn.Linear(128,n*4))
    def forward(self,o,ad=None,ed=None):return self.net(o.flatten(1)).reshape(-1,self.n,4)

class ActorCritic(nn.Module):
    def __init__(self,n,kind='mappo'):
        super().__init__()
        self.actor=FullRelation(9,4) if kind in ('relation_ppo','stage_ppo') else DistanceEncoder(9,4) if kind=='distance_ppo' else MLP(9,4)
        if INFO_MODE is not None:self.actor=InformationActor(n,INFO_MODE)
        self.critic=nn.Sequential(nn.Linear(n*9,128),nn.Tanh(),nn.Linear(128,1))
    def forward(self,o,ad=None,ed=None):return self.actor(o,ad,ed)
    def value(self,o):return self.critic(o.flatten(1)).squeeze(-1)

def tensor(x): return torch.as_tensor(x,dtype=torch.float32)
def inputs(env,kind):
    o=tensor(env.observation()); mode={'distance_ppo':'distance','stage_ppo':'stage'}.get(kind,kind if kind in ('distance','stage') else 'full')
    ad,ed=env.graph(mode)
    if kind in ('idqn','vdn','qmix'): ad[:]=0; ed[:]=0
    return o,tensor(ad),tensor(ed),torch.as_tensor(env.action_mask())
def model_for(kind,n):
    if kind=='centralized':return Centralized(n)
    if kind=='mappo' or kind.endswith('_ppo'):return ActorCritic(n,kind)
    if kind in ('idqn','vdn'): return MLP(9,4)
    if kind=='qmix': return QMIX(9,n,4)
    if kind=='distance': return DistanceEncoder(9,4)
    return FullRelation(9,4)
def choose(model,state,eps=0):
    o,ad,ed,mask=state
    with torch.no_grad(): q=model(o[None],ad[None],ed[None])[0].masked_fill(~mask,-1e9)
    a=q.argmax(-1)
    for i in range(len(a)):
        if random.random()<eps: a[i]=random.choice(torch.where(mask[i])[0].tolist())
    return a
def total(model,q,o,kind): return model.mix(q,o) if kind=='qmix' else q.sum(-1)
def potential(env):
    # Remaining route fraction, revealed requests only. Terminal potential is
    # zero, including horizon truncation: the undiscounted sum telescopes.
    if env.done:return np.zeros(env.n)
    phi=np.zeros(env.n)
    for i,r in enumerate(env.requests):
        if env.completed[i] or env.time<r['release_min']:continue
        left=sum(env.length[a] for a in r['route_arcs'][env.index[i]:])-env.offset[i]
        phi[i]=-left/r['route_km']
    return phi
def save_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def train_model(kind,seed,args,out):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if kind=='mappo' or kind.endswith('_ppo'):return train_ppo(kind,seed,args,out)
    model=model_for(kind,args.fleet); target=copy.deepcopy(model); opt=torch.optim.Adam(model.parameters(),lr=.0005)
    replay=deque(maxlen=5000); logs=[]; step=0; started=time.perf_counter()
    for ep in range(args.episodes):
        env=ArcSimulator(args.fleet,seed*100000+ep); state=inputs(env,kind); done=False; score=0
        while not done:
            a=choose(model,state,max(.05,1-ep/max(1,args.episodes-1)))
            before=potential(env); _,r,done,info=env.step(a.numpy()); nxt=inputs(env,kind)
            learning_reward=r/200+args.shaping*(args.gamma*potential(env)-before)
            replay.append((state,a,tensor(learning_reward),nxt,float(done))); score+=float(r.sum()); state=nxt; step+=1
            if len(replay)>=32 and step%4==0:
                batch=random.sample(replay,32)
                o,ad,ed,mask=[torch.stack([b[0][i] for b in batch]) for i in range(4)]
                no,nad,ned,nmask=[torch.stack([b[3][i] for b in batch]) for i in range(4)]
                actions=torch.stack([b[1] for b in batch]); rewards=torch.stack([b[2] for b in batch]); d=tensor([b[4] for b in batch])
                active=mask[:,:,1:].any(-1)
                q=model(o,ad,ed).gather(-1,actions[:,:,None]).squeeze(-1)*active
                with torch.no_grad():
                    # Double-Q target with admissible actions on next state.
                    na=model(no,nad,ned).masked_fill(~nmask,-1e9).argmax(-1)
                    nq=target(no,nad,ned).gather(-1,na[:,:,None]).squeeze(-1)*nmask[:,:,1:].any(-1)
                    y=rewards+args.gamma*(1-d[:,None])*nq if kind=='idqn' else rewards.sum(-1)+args.gamma*(1-d)*total(target,nq,no,kind)
                pred=q if kind=='idqn' else total(model,q,o,kind)
                loss=F.smooth_l1_loss(pred[active],y[active]) if kind=='idqn' else F.smooth_l1_loss(pred,y)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),10); opt.step()
            if step%200==0:target.load_state_dict(model.state_dict())
        logs.append({'method':kind,'seed':seed,'episode':ep,'reward':score,'completed':info['completed'],'cost':float(info['cost'])})
        if (ep+1)%10==0:
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'episode':ep+1,'seed':seed},out/f'{kind}_{seed}_partial.pt')
            save_csv(out/f'{kind}_{seed}_training.csv',logs)
    elapsed=time.perf_counter()-started
    torch.save({'model':model.state_dict(),'seed':seed,'config':vars(args),'training_seconds':elapsed},out/f'{kind}_{seed}.pt')
    save_csv(out/f'{kind}_{seed}_training.csv',logs)
    return model,elapsed

def train_ppo(kind,seed,args,out):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=ActorCritic(args.fleet,kind); opt=torch.optim.Adam(model.parameters(),lr=.0005); logs=[]; started=time.perf_counter()
    for ep in range(args.episodes):
        env=ArcSimulator(args.fleet,seed*100000+ep); done=False; rollout=[]; score=0
        while not done:
            state=inputs(env,kind); o,ad,ed,mask=state
            with torch.no_grad():
                dist=torch.distributions.Categorical(logits=model(o[None],ad[None],ed[None])[0].masked_fill(~mask,-1e9)); action=dist.sample(); lp=dist.log_prob(action); value=model.value(o[None])[0]
            before=potential(env); _,r,done,info=env.step(action.numpy()); score+=float(r.sum())
            shaped=r.sum()/200+args.shaping*(args.gamma*potential(env).sum()-before.sum())
            rollout.append((o,mask,action,lp,value,float(shaped),ad,ed))
        rewards=[t[5] for t in rollout]; values=[float(t[4]) for t in rollout]; adv=[]; gae=0
        for t in reversed(range(len(rollout))):
            delta=rewards[t]+(args.gamma*values[t+1] if t+1<len(values) else 0)-values[t]; gae=delta+args.gamma*.95*gae; adv.append(gae)
        advantage=tensor(adv[::-1]); returns=advantage+tensor(values); advantage=(advantage-advantage.mean())/advantage.std(unbiased=False).clamp(min=1e-6)
        O=torch.stack([t[0] for t in rollout]); MASK=torch.stack([t[1] for t in rollout]); A=torch.stack([t[2] for t in rollout]); OLD=torch.stack([t[3] for t in rollout]); AD=torch.stack([t[6] for t in rollout]); ED=torch.stack([t[7] for t in rollout])
        for epoch in range(4):
            # Gradient accumulation is the same full-rollout loss, without
            # materializing every pairwise message at large fleet sizes.
            opt.zero_grad(); chunk=4 if args.fleet>=50 else len(O)
            for start in range(0,len(O),chunk):
                sl=slice(start,min(start+chunk,len(O)))
                dist=torch.distributions.Categorical(logits=model(O[sl],AD[sl],ED[sl]).masked_fill(~MASK[sl],-1e9)); ratio=(dist.log_prob(A[sl])-OLD[sl]).exp(); expanded=advantage[sl,None]
                actor=-torch.minimum(ratio*expanded,ratio.clamp(.8,1.2)*expanded).mean()
                critic=F.mse_loss(model.value(O[sl]),returns[sl]); loss=actor+.5*critic-.01*dist.entropy().mean()
                (loss*(len(O[sl])/len(O))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10); opt.step()
        logs.append({'method':kind,'seed':seed,'episode':ep,'reward':score,'completed':info['completed'],'cost':float(info['cost'])})
        if (ep+1)%10==0:
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'episode':ep+1},out/f'{kind}_{seed}_partial.pt'); save_csv(out/f'{kind}_{seed}_training.csv',logs)
    elapsed=time.perf_counter()-started; torch.save({'model':model.state_dict(),'seed':seed,'config':vars(args),'training_seconds':elapsed},out/f'{kind}_{seed}.pt'); save_csv(out/f'{kind}_{seed}_training.csv',logs)
    return model,elapsed

def evaluate(kind,model,seed,args,seconds,out):
    rows=[]
    for test in range(args.tests):
        env=ArcSimulator(args.fleet,args.test_seed_base+test); state=inputs(env,kind); done=False; infer=0.; calls=0
        (out/f'instance_{test}.json').write_text(json.dumps(env.requests,indent=2),encoding='utf8')
        while not done:
            start=time.perf_counter(); a=choose(model,state); infer+=time.perf_counter()-start; calls+=1
            _,r,done,info=env.step(a.numpy()); state=inputs(env,kind)
        rows.append({'method':kind,'training_seed':seed,'test_id':test,'objective':200*info['completed']-float(info['cost']),'cost':float(info['cost']),'fuel_saving':float(info['saving']),'completion_rate':info['completed']/args.fleet,'late':info['late'],'inference_ms':infer*1000/calls,'training_seconds':seconds,'platoon_vehicle_steps':sum(k*v for k,v in env.size_counts.items()),'size_2':env.size_counts.get(2,0),'size_3':env.size_counts.get(3,0),'size_4':env.size_counts.get(4,0),'size_5':env.size_counts.get(5,0)})
    save_csv(out/f'{kind}_{seed}_test.csv',rows)
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--fleet',type=int,default=20); p.add_argument('--episodes',type=int,default=100); p.add_argument('--seeds',type=int,default=5); p.add_argument('--tests',type=int,default=20); p.add_argument('--methods',default='idqn,vdn,distance,stage,full,qmix,mappo,centralized'); p.add_argument('--output',default='results_network_v2'); p.add_argument('--gamma',type=float,default=1.0); p.add_argument('--shaping',type=float,default=1.0); p.add_argument('--test-seed-base',type=int,default=30000000); args=p.parse_args()
    out=ROOT/args.output; out.mkdir(exist_ok=True); (out/'protocol.json').write_text(json.dumps(vars(args),indent=2))
    rows=[]
    for kind in args.methods.split(','):
        for seed in range(args.seeds):
            model,secs=train_model(kind,seed,args,out); rows+=evaluate(kind,model,seed,args,secs,out); save_csv(out/'raw_metrics.csv',rows)
            print(f'Completed {kind} seed {seed}: {len(rows)} saved test rows',flush=True)
    summary=[]
    # Statistical units are training seeds, not pooled dependent test episodes.
    for kind in args.methods.split(','):
        selected=[r for r in rows if r['method']==kind]; item={'method':kind,'training_seeds':args.seeds,'tests_per_seed':args.tests}
        for metric in ('objective','cost','fuel_saving','completion_rate','late','inference_ms','training_seconds'):
            seed_means=np.array([np.mean([r[metric] for r in selected if r['training_seed']==s]) for s in range(args.seeds)])
            item[metric+'_mean']=float(seed_means.mean()); item[metric+'_seed_std']=float(seed_means.std(ddof=1)) if args.seeds>1 else 0.
        summary.append(item)
    save_csv(out/'summary.csv',summary)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
