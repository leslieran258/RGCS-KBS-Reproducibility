"""Matched validation-only relational learning and counterfactual credit study.

COMA-inspired action-marginal baseline with Monte Carlo PPO, not original COMA.
No batching rule or physical-prior action override. Frozen SI-1 untouched.
"""
import argparse,hashlib,json,random,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import run_physical_kbs as p
import run_network_experiments as r
from final_main_experiments import MLP,DistanceEncoder,FullRelation

OUT=p.ROOT/'results_si4_credit_development'
CASES={'nominal':{},'wait_low':p.CONFIGS['wait_low'],'wait_medium':p.CONFIGS['wait_medium']}

def inputs(env,kind):
    o,ad,ed,mask=r.inputs(env,kind)
    revealed=o.abs().sum(-1)>0
    extra=torch.zeros(env.n,2)
    extra[revealed,0]=env.time/1440
    extra[revealed,1]=env.waiting_cost/.5
    return torch.cat([o,extra],-1),ad,ed,mask

class Model(nn.Module):
    def __init__(self,n,kind,credit):
        super().__init__();self.n=n;self.credit=credit
        self.actor=FullRelation(11,4) if kind=='relation_ppo' else DistanceEncoder(11,4) if kind=='distance_ppo' else MLP(11,4)
        # Both credit ablations have identical central critic parameter counts.
        self.critic=nn.Sequential(nn.Linear(n*16,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,4))
    def forward(self,o,ad,ed):return self.actor(o,ad,ed)
    def q(self,o,actions):
        b=o.shape[0];joint=F.one_hot(actions,4).float()
        other=joint[:,None].expand(b,self.n,self.n,4).clone()
        own=torch.eye(self.n,dtype=torch.bool)[None,:,:,None]
        other=other.masked_fill(own,0)
        if self.credit=='state':other=other*0
        identity=torch.eye(self.n)[None].expand(b,-1,-1)
        state=o.flatten(1)[:,None].expand(-1,self.n,-1)
        return self.critic(torch.cat([state,other.flatten(2),identity],-1))

def evaluate(model,kind,base=76000000):
    rows=[];model.eval()
    for setting,cfg in CASES.items():
        for test in range(20):
            env=p.make_factory(cfg)(20,base+test);score=0.
            while not env.done:
                state=inputs(env,kind);a=r.choose(model,state).numpy()
                _,reward,_,info=env.step(a);score+=float(reward.sum())
            assert abs(score-(200*info['completed']-info['cost']))<1e-5
            rows.append(dict(setting=setting,instance_seed=base+test,objective=score,completion=env.completed.mean(),late=env.late,fuel_liters=env.fuel_liters))
    return rows

def train(kind,credit,seed,out,episodes):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=Model(20,kind,credit);opt=torch.optim.Adam(model.parameters(),lr=.0005)
    logs=[];start=time.perf_counter()
    for ep in range(episodes):
        setting=list(CASES)[ep%3];env=p.make_factory(CASES[setting])(20,74000000+seed*100000+ep)
        roll=[];score=0.
        while not env.done:
            o,ad,ed,mask=inputs(env,kind);active=mask[:,1:].any(-1)
            with torch.no_grad():
                dist=torch.distributions.Categorical(logits=model(o[None],ad[None],ed[None])[0].masked_fill(~mask,-1e9))
                a=dist.sample();lp=dist.log_prob(a)
                baseline=(dist.probs*model.q(o[None],a[None])[0]).sum(-1)
            _,reward,_,info=env.step(a.numpy());score+=float(reward.sum())
            # Exact unshaped team reward, only a positive constant rescaling.
            roll.append((o,ad,ed,mask,active,a,lp,baseline,float(reward.sum())/4000))
        target=[];g=0.
        for t in reversed(roll):g=t[8]+g;target.append(g)
        returns=r.tensor(target[::-1])[:,None].expand(-1,20)
        O,AD,ED,MASK,ACTIVE,A,OLD,B=[torch.stack([x[i] for x in roll]) for i in range(8)]
        advantage=returns-B
        advantage=(advantage-advantage[ACTIVE].mean())/advantage[ACTIVE].std(unbiased=False).clamp(min=1e-6)
        for _ in range(4):
            dist=torch.distributions.Categorical(logits=model(O,AD,ED).masked_fill(~MASK,-1e9))
            ratio=(dist.log_prob(A)-OLD).exp()
            actor=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage)[ACTIVE].mean()
            pred=model.q(O,A).gather(-1,A[...,None]).squeeze(-1)
            critic=F.mse_loss(pred[ACTIVE],returns[ACTIVE])
            loss=actor+.5*critic-.01*dist.entropy()[ACTIVE].mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
        logs.append(dict(episode=ep,setting=setting,objective=score,completed=info['completed'],cost=info['cost']))
        if (ep+1)%10==0:
            r.save_csv(out/'training.csv',logs)
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),episode=ep+1,seed=seed),out/'partial.pt')
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),episodes=episodes,seed=seed,kind=kind,credit=credit,seconds=time.perf_counter()-start),out/'final.pt')
    return model

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--episodes',type=int,default=100);args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    protocol=dict(stage='development only, no acceptance certificate',episodes=args.episodes,seeds=[0,1,2],
                  kinds=['mappo','distance_ppo','relation_ppo'],credits=['state','counterfactual'],
                  cases=CASES,training_base=74000000,validation_base=76000000,validation_instances=20,
                  gamma=1,lambda_mc=1,ppo_updates_per_episode=4,lr=.0005,
                  shared_observations='original nine + revealed public clock and waiting-cost coefficient; hidden rows zero',
                  selection='mean across ALL three waiting scenarios and seeds; retain all failures',
                  future_confirmation='fresh seeds only after design and baseline tuning frozen',
                  reference='Foerster et al., COMA, arXiv:1705.08926; MC PPO adaptation, not a novel COMA claim')
    file=OUT/'protocol.json'
    if file.exists():assert json.loads(file.read_text())==protocol
    file.write_text(json.dumps(protocol,indent=2))
    hashes={n:hashlib.sha256((p.ROOT/n).read_bytes()).hexdigest() for n in p.SOURCES+['improve_si4_credit.py']}
    hf=OUT/'source_hashes.json'
    if hf.exists():assert json.loads(hf.read_text())==hashes
    hf.write_text(json.dumps(hashes,indent=2))
    for n in hashes:
        dest=OUT/'source'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p.ROOT/n,dest)
    summaries=[]
    for kind in protocol['kinds']:
        for credit in protocol['credits']:
            for seed in protocol['seeds']:
                out=OUT/f'{kind}_{credit}_{seed}';out.mkdir(exist_ok=True)
                if (out/'final.pt').exists():
                    model=Model(20,kind,credit);model.load_state_dict(torch.load(out/'final.pt',weights_only=False)['model'])
                else:model=train(kind,credit,seed,out,args.episodes)
                rows=p.numeric_rows(out/'validation.csv') if (out/'validation.csv').exists() else evaluate(model,kind)
                r.save_csv(out/'validation.csv',rows)
                s=dict(kind=kind,credit=credit,seed=seed,objective=float(np.mean([x['objective'] for x in rows])),completion=float(np.mean([x['completion'] for x in rows])),actor_parameters=sum(x.numel() for x in model.actor.parameters()),critic_parameters=sum(x.numel() for x in model.critic.parameters()))
                summaries.append(s);r.save_csv(OUT/'summary.csv',summaries);print(json.dumps(s),flush=True)
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(models=18,validation_records=1080,training_episodes=18*args.episodes,qualification='Development only; no superiority or KBS readiness established'),indent=2))

if __name__=='__main__':main()
