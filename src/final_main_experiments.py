"""Main reproducible MARL experiment suite for the KBS revision.

It compares shared independent Q-learning, graph-free VDN, distance-graph
VDN, knowledge-guided relation-aware VDN, and QMIX.  Every seed is checkpointed
immediately; raw held-out episode metrics and aggregate statistics are written
under results_main/.
"""
import argparse, copy, csv, json, random, time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

import train

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@dataclass
class T:
    o: torch.Tensor; a: torch.Tensor; r: float; no: torch.Tensor; d: float
    adj: torch.Tensor; nadj: torch.Tensor; edge: torch.Tensor; nedge: torch.Tensor

class Replay:
    def __init__(self, n=12000): self.x=deque(maxlen=n)
    def add(self, *z): self.x.append(T(*z))
    def sample(self, n):
        b=random.sample(self.x,n)
        return tuple(torch.stack([getattr(t,k) for t in b]).to(DEVICE) if k not in ('r','d') else torch.tensor([getattr(t,k) for t in b],device=DEVICE,dtype=torch.float32) for k in ('o','a','r','no','d','adj','nadj','edge','nedge'))
    def __len__(self): return len(self.x)

class MLP(nn.Module):
    def __init__(self, f,a):
        super().__init__(); self.net=nn.Sequential(nn.Linear(f,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,a))
    def forward(self,o,adj=None,edge=None): return self.net(o)

class DistanceEncoder(nn.Module):
    def __init__(self,f,a):
        super().__init__(); self.self_=nn.Linear(f,64); self.neigh=nn.Linear(f,64); self.out=nn.Sequential(nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,a))
    def forward(self,o,adj,edge=None):
        deg=adj.sum(-1,keepdim=True).clamp(min=1); n=torch.bmm(adj,o)/deg
        return self.out(torch.cat([self.self_(o),self.neigh(n)],-1))

class FullRelation(nn.Module):
    def __init__(self,f,a):
        super().__init__(); self.model=train.CTDE_GNN_VDN(f,64,64,a)
    def forward(self,o,adj,edge): return self.model(o,adj,edge)

class QMIX(nn.Module):
    def __init__(self,f,n,a):
        super().__init__(); self.agent=MLP(f,a); self.n=n; s=f*n; self.w1=nn.Linear(s,n*32); self.b1=nn.Linear(s,32); self.w2=nn.Linear(s,32); self.b2=nn.Linear(s,1)
    def forward(self,o,adj=None,edge=None): return self.agent(o)
    def mix(self,q,o):
        s=o.flatten(1); w1=self.w1(s).abs().view(-1,self.n,32); h=F.elu(torch.bmm(q.unsqueeze(1),w1).squeeze(1)+self.b1(s)); return (h*self.w2(s).abs()).sum(-1)+self.b2(s).squeeze(-1)

def distance_graph(obs):
    pos=obs[:,0]; active=obs[:,7]>0; d=(pos[:,None]-pos[None,:]).abs()
    return ((d<=20)&active[:,None]&active[None,:]&(~torch.eye(len(pos),dtype=torch.bool))).float()

def graph_for(kind,env,obs):
    if kind=='distance': return distance_graph(obs), torch.zeros(len(obs),len(obs),train.EDGE_FEAT_DIM)
    if kind=='full': return env.build_interaction_graph(obs)
    return torch.zeros(len(obs),len(obs)), torch.zeros(len(obs),len(obs),train.EDGE_FEAT_DIM)

def make_model(kind,n):
    if kind in ('idqn','vdn'): return MLP(train.NODE_FEAT_DIM,train.NUM_ACTIONS).to(DEVICE)
    if kind=='distance': return DistanceEncoder(train.NODE_FEAT_DIM,train.NUM_ACTIONS).to(DEVICE)
    if kind=='full': return FullRelation(train.NODE_FEAT_DIM,train.NUM_ACTIONS).to(DEVICE)
    return QMIX(train.NODE_FEAT_DIM,n,train.NUM_ACTIONS).to(DEVICE)

def initial_requests(n): return [[i,0,300+(i%4)*30,10000+1000*(i%5)] for i in range(n//2)]

def act(model,o,adj,e,eps):
    with torch.no_grad(): q=model(o.unsqueeze(0).to(DEVICE),adj.unsqueeze(0).to(DEVICE),e.unsqueeze(0).to(DEVICE)).squeeze(0).cpu()
    q[o[:,8]>0,0]=-1e9
    a=q.argmax(-1); mask=torch.rand(len(a))<eps; a[mask]=torch.randint(train.NUM_ACTIONS,(int(mask.sum()),))
    moving_wait=(o[:,8]>0)&(a==0)
    a[moving_wait]=torch.randint(1,train.NUM_ACTIONS,(int(moving_wait.sum()),))
    a[o[:,7]==0]=0
    return a

def qtotal(model,q,o,kind): return model.mix(q,o) if kind=='qmix' else q.sum(-1)

def train_seed(kind,seed,n,episodes,out):
    random.seed(seed); torch.manual_seed(seed); train.NUM_AGENTS=n; train.MAX_PLATOON_SIZE=5; train.WAIT_COST=0.0
    model=make_model(kind,n); target=copy.deepcopy(model); opt=torch.optim.Adam(model.parameters(),lr=1e-3); buf=Replay(); log=[]; step=0
    for ep in range(episodes):
        env=train.DummyTruckEnv(n); env.load_initial_requests(initial_requests(n)); o=env.obs.clone(); adj,e=graph_for(kind,env,o); done=False; er=0.
        while not done:
            eps=max(.05,1-step/(episodes*54)*.95); a=act(model,o,adj,e,eps); no,_,r,done,*_=env.step(a); nadj,ne=graph_for(kind,env,no)
            buf.add(o,a,r,no,float(done),adj,nadj,e,ne); o,adj,e=no,nadj,ne; er+=r; step+=1
            if len(buf)>=64 and step%2==0:
                O,A,R,NO,D,AD,NAD,E,NE=buf.sample(32); q=model(O,AD,E).gather(-1,A.unsqueeze(-1)).squeeze(-1); qt=qtotal(model,q,O,kind)
                with torch.no_grad():
                    next_values=target(NO,NAD,NE)
                    next_values[:,:,0]=next_values[:,:,0].masked_fill(NO[:,:,8]>0,-1e9)
                    nq=next_values.max(-1).values
                    if kind=='idqn':
                        # Each independent utility learns its own target from
                        # shared team reward, without value decomposition.
                        y=R.unsqueeze(-1)+.99*(1-D.unsqueeze(-1))*nq
                    else:
                        y=R+.99*(1-D)*qtotal(target,nq,NO,kind)
                loss=F.smooth_l1_loss(q if kind=='idqn' else qt,y); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),10); opt.step()
            if step%200==0: target.load_state_dict(model.state_dict())
        log.append({'seed':seed,'method':kind,'episode':ep+1,'training_reward':er})
    torch.save({'state_dict':model.state_dict(),'seed':seed,'method':kind,'episodes':episodes},out/f'checkpoint_{kind}_seed{seed}.pt')
    return model,log

def evaluate(kind,model,seed,n,tests):
    rows=[]; model.eval()
    for t in range(tests):
        random.seed(10000+seed*100+t); torch.manual_seed(10000+seed*100+t); env=train.DummyTruckEnv(n); env.load_initial_requests(initial_requests(n)); o=env.obs.clone(); adj,e=graph_for(kind,env,o); done=False; cost=saved=platoon=0.; start=time.perf_counter(); decisions=0
        while not done:
            a=act(model,o,adj,e,0); no,_,_,done,late,early,c,p,s=env.step(a); cost+=c; saved+=s; platoon+=p; o=no; adj,e=graph_for(kind,env,o); decisions+=1
        rows.append({'method':kind,'seed':seed,'test_instance':t,'unshaped_operating_objective':-cost,'operating_cost':cost,'fuel_saving':saved,'platooning_truck_steps':platoon,'latency_ms_per_decision':1000*(time.perf_counter()-start)/decisions})
    return rows

def write(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def summarize(rows):
    out=[]
    for m in sorted(set(x['method'] for x in rows)):
        x=[r for r in rows if r['method']==m]; d={'method':m,'n':len(x)}
        for k in ('unshaped_operating_objective','operating_cost','fuel_saving','platooning_truck_steps','latency_ms_per_decision'):
            z=torch.tensor([r[k] for r in x],dtype=torch.float64); d[k+'_mean']=float(z.mean()); d[k+'_std']=float(z.std(unbiased=False)); d[k+'_ci95']=float(1.96*z.std(unbiased=False)/(len(z)**.5))
        out.append(d)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--episodes',type=int,default=80); p.add_argument('--seeds',type=int,default=5); p.add_argument('--seed-offset',type=int,default=0); p.add_argument('--tests',type=int,default=20); p.add_argument('--fleet',type=int,default=10); p.add_argument('--methods',default='idqn,vdn,distance,full,qmix'); a=p.parse_args()
    out=ROOT/'results_principal_corrected'; out.mkdir(exist_ok=True); allrows=[]; logs=[]
    methods=a.methods.split(',')
    for kind in methods:
        for seed in range(a.seed_offset,a.seed_offset+a.seeds):
            model,lg=train_seed(kind,seed,a.fleet,a.episodes,out); logs+=lg; allrows+=evaluate(kind,model,seed,a.fleet,a.tests); write(out/'raw_test_metrics_partial.csv',allrows); write(out/'training_log_partial.csv',logs)
    summary=summarize(allrows); write(out/'main_summary.csv',summary); write(out/'raw_test_metrics.csv',allrows); write(out/'training_log.csv',logs)
    (out/'protocol.json').write_text(json.dumps(vars(a)|{'methods':methods,'objective':'negative operating cost, excluding potential shaping'},indent=2),encoding='utf8')
    plt.figure(figsize=(8,4)); plt.bar([r['method'] for r in summary],[r['unshaped_operating_objective_mean'] for r in summary],yerr=[r['unshaped_operating_objective_ci95'] for r in summary],capsize=4); plt.ylabel('Unshaped operating objective'); plt.tight_layout(); plt.savefig(out/'main_comparison.png',dpi=220)
    print(json.dumps(summary,indent=2)); print(out)
if __name__=='__main__': main()
