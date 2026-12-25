"""Fresh fixed-budget external learning benchmarks; original experiment files are read-only."""
import argparse,copy,csv,hashlib,json,os,random,shutil,statistics,subprocess,sys,time,traceback
from collections import deque
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import run_physical_kbs as p

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_learning_benchmark_20261015'
METHODS=['idqn','vdn','qmix','mappo'];FLEETS=[20,50,100,200];SEEDS=list(range(5));EPISODES=500
FACTORY=p.make_factory({});Z=torch.zeros(1,1);E=torch.zeros(1,1,1)
torch.set_num_threads(1)
def atomic_json(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');os.replace(tmp,path)
def state(env):
 return p.runner.tensor(env.observation()),Z,E,torch.as_tensor(env.action_mask())
def rng_state():return (random.getstate(),np.random.get_state(),torch.get_rng_state())
def restore_rng(s):random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2])
def episode(model,kind,fleet,seed,actions=None):
 env=FACTORY(fleet,seed);score=0.;trace=[];started=time.perf_counter()
 while not env.done:
  mask=env.action_mask()
  if actions is None:a=p.runner.choose(model,state(env)).numpy()
  else:a=np.asarray(actions[len(trace)],dtype=int)
  assert all(mask[i,int(a[i])] for i in range(fleet))
  trace.append(a.tolist());_,r,_,info=env.step(a.copy());score+=float(r.sum())
 assert abs(score-(200*info['completed']-info['cost']))<1e-5
 assert abs(env.fuel_liters-env.engine_liters-env.drag_liters-env.rolling_liters)<1e-7
 return dict(objective=score,cost=info['cost'],completion=info['completed']/fleet,late=env.late,
     fuel_liters=env.fuel_liters,saved_liters=env.saved_liters,
     Rplatoon=100*env.saved_liters/max(env.saved_liters+env.fuel_liters,1e-12),
     episode_seconds=time.perf_counter()-started,steps=len(trace)),trace,env.requests
def validate(model,kind,fleet,validation_episode=None,out=None):
 saved=rng_state();model.eval()
 rows=[episode(model,kind,fleet,540000000+fleet*10000+j)[0] for j in range(5)]
 restore_rng(saved);model.train()
 result={k:statistics.mean(r[k] for r in rows) for k in ['objective','completion','late','fuel_liters']}
 if out is not None:
  best=out/'validation_best.pt';meta=out/'validation_best.json'
  previous=json.loads(meta.read_text()) if meta.exists() else None
  if previous is None or result['objective']>previous['objective']+1e-9:
   torch.save(dict(model=model.state_dict(),episode=validation_episode,validation=result),best)
   atomic_json(meta,dict(episode=validation_episode,**result))
 return result
def train(kind,fleet,seed,out,episodes=EPISODES,validation=True):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 model=p.runner.model_for(kind,fleet);target=None if kind=='mappo' else copy.deepcopy(model)
 opt=torch.optim.Adam(model.parameters(),lr=.0005);replay=deque(maxlen=5000);logs=[];vals=[];step=0;start_ep=0;elapsed=0.
 resume=out/'resume.pt';final=out/'final.pt';out.mkdir(parents=True,exist_ok=True)
 if final.exists():
  cp=torch.load(final,weights_only=False,map_location='cpu');assert cp['episodes']==episodes
  model.load_state_dict(torch.load(out/'validation_best.pt',weights_only=False,map_location='cpu')['model'] if validation else cp['model']);return model,cp['training_seconds']
 if resume.exists():
  cp=torch.load(resume,weights_only=False,map_location='cpu');model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer'])
  if target is not None:target.load_state_dict(cp['target'])
  start_ep=cp['episode'];step=cp['step'];replay=deque(cp['replay'],maxlen=5000);logs=cp['logs'];vals=cp['validation'];elapsed=cp['training_seconds'];restore_rng(cp['rng'])
 started=time.perf_counter();model.train()
 for ep in range(start_ep,episodes):
  env=FACTORY(fleet,seed*100000+ep);score=0.;losses=[]
  if kind!='mappo':
   s=state(env)
   while not env.done:
    action=p.runner.choose(model,s,max(.05,1-ep/max(1,episodes-1)));before=p.runner.potential(env)
    _,r,done,info=env.step(action.numpy());ns=state(env)
    reward=r/200+(p.runner.potential(env)-before)
    replay.append((s,action,p.runner.tensor(reward),ns,float(done)));s=ns;step+=1;score+=float(r.sum())
    if len(replay)>=32 and step%4==0:
     batch=random.sample(replay,32)
     o,ad,ed,mask=[torch.stack([b[0][i] for b in batch]) for i in range(4)]
     no,nad,ned,nmask=[torch.stack([b[3][i] for b in batch]) for i in range(4)]
     actions=torch.stack([b[1] for b in batch]);rewards=torch.stack([b[2] for b in batch]);d=p.runner.tensor([b[4] for b in batch]);active=mask[:,:,1:].any(-1)
     q=model(o,ad,ed).gather(-1,actions[:,:,None]).squeeze(-1)*active
     with torch.no_grad():
      na=model(no,nad,ned).masked_fill(~nmask,-1e9).argmax(-1)
      nq=target(no,nad,ned).gather(-1,na[:,:,None]).squeeze(-1)*nmask[:,:,1:].any(-1)
      y=rewards+(1-d[:,None])*nq if kind=='idqn' else rewards.sum(-1)+(1-d)*p.runner.total(target,nq,no,kind)
     pred=q if kind=='idqn' else p.runner.total(model,q,o,kind)
     loss=F.smooth_l1_loss(pred[active],y[active]) if kind=='idqn' else F.smooth_l1_loss(pred,y)
     opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10);opt.step();losses.append(float(loss.detach()))
    if step%200==0:target.load_state_dict(model.state_dict())
  else:
   roll=[]
   while not env.done:
    o,ad,ed,mask=state(env)
    with torch.no_grad():
     dist=torch.distributions.Categorical(logits=model(o[None],ad[None],ed[None])[0].masked_fill(~mask,-1e9));action=dist.sample();lp=dist.log_prob(action);value=model.value(o[None])[0]
    before=p.runner.potential(env);_,r,done,info=env.step(action.numpy());score+=float(r.sum());step+=1
    shaped=r.sum()/200+p.runner.potential(env).sum()-before.sum();roll.append((o,mask,action,lp,value,float(shaped)))
   rewards=[t[5] for t in roll];values=[float(t[4]) for t in roll];adv=[];gae=0.
   for t in reversed(range(len(roll))):
    delta=rewards[t]+(values[t+1] if t+1<len(values) else 0)-values[t];gae=delta+.95*gae;adv.append(gae)
   advantage=p.runner.tensor(adv[::-1]);returns=advantage+p.runner.tensor(values);advantage=(advantage-advantage.mean())/advantage.std(unbiased=False).clamp(min=1e-6)
   O=torch.stack([t[0] for t in roll]);MASK=torch.stack([t[1] for t in roll]);A=torch.stack([t[2] for t in roll]);OLD=torch.stack([t[3] for t in roll]);chunk=4 if fleet>=50 else len(O)
   for _ in range(4):
    opt.zero_grad()
    for start in range(0,len(O),chunk):
     sl=slice(start,min(start+chunk,len(O)));dist=torch.distributions.Categorical(logits=model(O[sl]).masked_fill(~MASK[sl],-1e9));ratio=(dist.log_prob(A[sl])-OLD[sl]).exp();expanded=advantage[sl,None]
     actor=-torch.minimum(ratio*expanded,ratio.clamp(.8,1.2)*expanded).mean();critic=F.mse_loss(model.value(O[sl]),returns[sl]);loss=actor+.5*critic-.01*dist.entropy().mean()
     (loss*(len(O[sl])/len(O))).backward();losses.append(float(loss.detach()))
    nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
  assert all(torch.isfinite(v).all() for v in model.state_dict().values())
  logs.append(dict(episode=ep+1,objective=score,completion=info['completed']/fleet,late=env.late,fuel_liters=env.fuel_liters,mean_loss=statistics.mean(losses) if losses else 0.))
  if validation and (ep+1)%100==0:vals.append(dict(episode=ep+1,**validate(model,kind,fleet,ep+1,out)));p.runner.save_csv(out/'validation_curve.csv',vals)
  if (ep+1)%10==0 or ep+1==episodes:
   p.runner.save_csv(out/'training_curve.csv',logs)
   atomic_json(out/'STATUS.json',dict(fleet=fleet,method=kind,seed=seed,episode=ep+1,total_episodes=episodes,elapsed_seconds=elapsed+time.perf_counter()-started))
  if (ep+1)%50==0 and ep+1<episodes:
   cp=dict(model=model.state_dict(),target=target.state_dict() if target else None,optimizer=opt.state_dict(),replay=list(replay),rng=rng_state(),episode=ep+1,step=step,logs=logs,validation=vals,training_seconds=elapsed+time.perf_counter()-started)
   tmp=out/'resume.tmp.pt';torch.save(cp,tmp);os.replace(tmp,resume)
 seconds=elapsed+time.perf_counter()-started
 torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),fleet=fleet,method=kind,seed=seed,episodes=episodes,training_seconds=seconds),final)
 if resume.exists():resume.unlink()
 if validation:
  selected=torch.load(out/'validation_best.pt',weights_only=False,map_location='cpu');model.load_state_dict(selected['model'])
 return model,seconds

def prepare():
 OUT.mkdir(exist_ok=True)
 protocol=dict(fleets=FLEETS,methods=METHODS,training_seeds=SEEDS,episodes_per_seed=EPISODES,
   expected_models=80,expected_learning_test_outputs=1600,test_instances_per_fleet=20,
   model='Current manuscript fixed-route SI fuel simulator; speeds 0/60/80/100, capacity5, one task/truck, release at0/10/20/30min',
   training='Fresh training at each fleet size; unchanged archived algorithm families/hyperparameters; highest independent validation mean objective checkpoint, all seeds retained',
   validation='Five independent validation instances per fleet every100 episodes; choose highest mean unshaped objective, ties choose earlier checkpoint; tests never used for selection or tuning',
   stopping='500 episodes for every model; not a convergence claim',
   test='Twenty fresh fixed-seed nominal test instances per fleet, generated and frozen before training; planner rerun and action-replayed on identical instances',
   evaluation='Greedy masked policy; raw physical objective, completion, lateness, actual/saved litres; independently replay saved primitive actions',
   memory_optimization='Omitted unused graph arrays only; MLP/QMIX/MAPPO outputs checked equal to original input interface',
   test_reference='fresh_reference_cases.json',torch_version=torch.__version__,numpy_version=np.__version__,cpu_threads_per_worker=1)
 dst=OUT/'protocol.json'
 if dst.exists():assert json.loads(dst.read_text())==protocol
 else:atomic_json(dst,protocol)
 names=p.SOURCES+[Path(__file__).name,'relational_planning_v51.py','relational_planning_v5.py','relational_planning_v4.py','relational_rollout_si6_fast.py','relational_rollout_si6_v3.py','relational_rollout_si6_v2.py','relational_rollout_si6.py','learning_development_rules.py','develop_temporal_coordination.py','improve_si4_credit.py']
 hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
 for name,h in hashes.items():
  target=OUT/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():shutil.copy2(ROOT/name,target)
  assert hashlib.sha256(target.read_bytes()).hexdigest()==h
 atomic_json(OUT/'source_hashes.json',hashes)
 cases=[dict(fleet=str(n),instance_seed=str(560000000+n*10000+j)) for n in FLEETS for j in range(20)]
 assert len(cases)==80
 atomic_json(OUT/'planner_test_cases.json',cases)
 instances=[]
 for c in cases:
  env=FACTORY(int(c['fleet']),int(c['instance_seed']));instances.append(dict(**c,requests=env.requests))
 atomic_json(OUT/'fresh_reference_cases.json',instances)
 atomic_json(OUT/'instance_hashes.json',dict(test_instances_sha256=hashlib.sha256((OUT/'fresh_reference_cases.json').read_bytes()).hexdigest(),test_seed_formula='560000000 + fleet*10000 + j, j=0..19',validation_seed_formula='540000000 + fleet*10000 + j, j=0..4'))
 for n in FLEETS:
  env=FACTORY(n,410000000);original=p.runner.inputs(env,'mappo');fast=state(env)
  for kind in METHODS:
   model=p.runner.model_for(kind,n).eval()
   with torch.no_grad():assert torch.equal(model(original[0][None],original[1][None],original[2][None]),model(fast[0][None],fast[1][None],fast[2][None]))
 atomic_json(OUT/'INPUT_EQUIVALENCE_VERIFIED.json',dict(fleets=FLEETS,methods=METHODS,identical_logits=True))

def worker(fleet,only_method=None,only_seed=None):
 cases=json.loads((OUT/'planner_test_cases.json').read_text());cases=[r for r in cases if int(r['fleet'])==fleet]
 for method in ([only_method] if only_method else METHODS):
  for seed in ([only_seed] if only_seed is not None else SEEDS):
   out=OUT/str(fleet)/method/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
   if (out/'COMPLETE.json').exists():continue
   model,seconds=train(method,fleet,seed,out);model.eval();rows=[]
   for case in cases:
    instance=int(case['instance_seed'])
    reference=OUT/'references'/f'{fleet}_{instance}.json'
    while not reference.exists():
     if (OUT/'FAILED_references.json').exists():raise RuntimeError('Planner reference generation failed')
     time.sleep(2)
    ref=json.loads(reference.read_text());case={**case,**ref['metrics']}
    metrics,actions,requests=episode(model,method,fleet,instance)
    replay,_,_=episode(None,method,fleet,instance,actions)
    for k in ['objective','cost','completion','late','fuel_liters','saved_liters']:assert abs(metrics[k]-replay[k])<1e-7
    row=dict(fleet=fleet,method=method,training_seed=seed,instance_seed=instance,training_seconds=seconds,**metrics,planner_objective=float(case['objective']),planner_fuel_liters=float(case['fuel_liters']))
    rows.append(row);atomic_json(out/f'test_{instance}.json',dict(requests=requests,actions=actions,metrics=row,replay_verified=True))
   p.runner.save_csv(out/'raw_test.csv',rows)
   atomic_json(out/'COMPLETE.json',dict(fleet=fleet,method=method,seed=seed,episodes=EPISODES,tests=20,replay_verified=True,model_sha256=hashlib.sha256((out/'validation_best.pt').read_bytes()).hexdigest(),selected_episode=json.loads((out/'validation_best.json').read_text())['episode']))
   print('COMPLETE',fleet,method,seed,'completion',statistics.mean(r['completion'] for r in rows),flush=True)
 if all((OUT/str(fleet)/m/f'seed{k}'/'COMPLETE.json').exists() for m in METHODS for k in SEEDS):atomic_json(OUT/f'COMPLETE_fleet{fleet}.json',dict(models=20,test_outputs=400,replay_verified=True))

def collect():
 rows=[];summaries=[]
 for n in FLEETS:
  assert (OUT/f'COMPLETE_fleet{n}.json').exists()
  for m in METHODS:
   local=[]
   for seed in SEEDS:
    out=OUT/str(n)/m/f'seed{seed}';assert (out/'COMPLETE.json').exists()
    with (out/'raw_test.csv').open() as f:local+=list(csv.DictReader(f))
   assert len(local)==100;rows+=local
   seeds=[statistics.mean(float(r['objective']) for r in local if int(r['training_seed'])==s) for s in SEEDS]
   fuel=statistics.mean(float(r['fuel_liters']) for r in local);planner=statistics.mean(float(r['planner_fuel_liters']) for r in local)
   summaries.append(dict(fleet=n,method=m,mean_objective=statistics.mean(seeds),SD_seed_objective=statistics.stdev(seeds),completion=statistics.mean(float(r['completion']) for r in local),late=statistics.mean(float(r['late']) for r in local),fuel_liters=fuel,planner_net_fuel_reduction_percent=100*(fuel-planner)/fuel if fuel>0 else None,seed_objectives=seeds))
 p.runner.save_csv(OUT/'raw_test.csv',rows);atomic_json(OUT/'SUMMARY.json',summaries)
 atomic_json(OUT/'REPLAY_VERIFIED.json',dict(models=80,raw_test_rows=1600,all_saved_actions_replayed=True))
 atomic_json(OUT/'COMPLETE.json',dict(models=80,training_episodes=40000,test_rows=1600,all_five_seeds=True))
 print('ALL FOUR-FLEET BENCHMARKS COMPLETE',flush=True)
def references():
 from relational_planning_v51 import Policy
 try:
  cases=json.loads((OUT/'planner_test_cases.json').read_text());target=OUT/'references';target.mkdir(exist_ok=True)
  for case in cases:
   n=int(case['fleet']);seed=int(case['instance_seed']);path=target/f'{n}_{seed}.json'
   if path.exists():continue
   env=FACTORY(n,seed);policy=Policy('relation_rollout',512);actions=[];score=0.
   while not env.done:
    action=policy.action(env);actions.append(action.tolist());_,reward,_,info=env.step(action.copy());score+=float(reward.sum())
   replay,_,requests=episode(None,'planner',n,seed,actions)
   assert abs(score-replay['objective'])<1e-7 and abs(env.fuel_liters-replay['fuel_liters'])<1e-7
   atomic_json(path,dict(fleet=n,instance_seed=seed,requests=requests,actions=actions,metrics=replay,replay_verified=True,planning_logs=policy.logs))
  atomic_json(OUT/'REFERENCES_COMPLETE.json',dict(instances=80,replayed=True))
 except Exception:
  atomic_json(OUT/'FAILED_references.json',dict(traceback=traceback.format_exc()));raise
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--job',nargs=3);ap.add_argument('--references',action='store_true');ap.add_argument('--smoke',action='store_true');ap.add_argument('--collect',action='store_true');args=ap.parse_args()
 if args.references:references()
 elif args.job:
  n,m,seed=args.job
  try:worker(int(n),m,int(seed))
  except Exception:
   atomic_json(OUT/f'FAILED_job_{n}_{m}_{seed}.json',dict(traceback=traceback.format_exc()));raise
 elif args.collect:collect()
 elif args.smoke:
  prepare()
  for m in METHODS:
   model,_=train(m,20,0,OUT/'smoke'/m,episodes=2,validation=False);metrics,actions,_=episode(model,m,20,590000000);replay,_,_=episode(None,m,20,590000000,actions);assert abs(metrics['objective']-replay['objective'])<1e-7
   result=validate(model,m,20,100,OUT/'smoke'/m);assert (OUT/'smoke'/m/'validation_best.pt').exists()
  atomic_json(OUT/'SMOKE_VERIFIED.json',dict(methods=METHODS,training_updates=True,action_replay=True,validation_checkpoint_saved=True));print('FORMAL SMOKE VERIFIED',flush=True)
 else:
  prepare();assert (OUT/'SMOKE_VERIFIED.json').exists()
  with (OUT/'console_references.log').open('a',encoding='utf-8') as log:
   ref=subprocess.Popen([sys.executable,__file__,'--references'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
   atomic_json(OUT/'RUNNING.json',dict(orchestrator_pid=os.getpid(),reference_pid=ref.pid,started_utc=time.time(),scheduling='four job slots; independent process per model'))
   def launch(job):
    n,m,seed=job;out=OUT/str(n)/m/f'seed{seed}'
    if (out/'COMPLETE.json').exists():return 0
    with (OUT/f'console_{n}_{m}_{seed}.log').open('a',encoding='utf-8') as stream:
     pr=subprocess.Popen([sys.executable,__file__,'--job',str(n),m,str(seed)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
     out.mkdir(parents=True,exist_ok=True);atomic_json(out/'PROCESS.json',dict(pid=pr.pid,started_utc=time.time()))
     return pr.wait()
   jobs=[(n,m,seed) for m in METHODS for seed in SEEDS for n in FLEETS]
   with ThreadPoolExecutor(max_workers=4) as pool:codes=list(pool.map(launch,jobs))
   assert ref.wait()==0,'reference process failed'
   assert not any(codes),codes
  collect()
if __name__=='__main__':main()
