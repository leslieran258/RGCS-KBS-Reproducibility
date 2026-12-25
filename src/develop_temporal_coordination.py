"""Development-only, disclosed periodic departure batching and catch-up.

No hidden requests inspected. A known clock is an added observation for ALL
controls. This is a hybrid controller, not an unchanged learned GNN policy.
"""
import json, hashlib
import numpy as np
import run_physical_kbs as p
import run_network_experiments as r

OUT=p.ROOT/'results_si3_temporal_development'

def action(env,period,catch):
    mask=env.action_mask();o=env.observation();ad,ed=env.graph('full')
    a=np.ones(env.n,dtype=int)
    # Clock batching never refers to future release schedules. Waiting is
    # only allowed before departure, and disabled if deadline slack is tight.
    phase=env.time%period if period else 0
    for i in range(env.n):
        if not mask[i,1]:a[i]=np.flatnonzero(mask[i])[0];continue
        remaining=o[i,3]*1200;slack=o[i,4]*1440
        delay=(period-phase)%period if period else 0
        if not env.departed[i] and delay>0 and slack>=remaining+delay:
            a[i]=0
        elif slack<remaining:
            feasible=[j for j in [1,2,3] if mask[i,j] and remaining*60/env.speeds[j]<=slack]
            a[i]=min(feasible) if feasible else np.flatnonzero(mask[i])[-1]
    if catch:
        for i in range(env.n):
            if not env.departed[i] or not mask[i,2]:continue
            # Never split a currently co-located cohort to chase another one.
            same=(abs(o[:,0]-o[i,0])<1e-6)&(abs(o[:,1]-o[i,1])<1e-7)&(o[:,3]>0)
            if same.sum()>1:continue
            for j in np.flatnonzero(ad[i]):
                gap=(o[j,1]-o[i,1])*350
                if ed[i,j,1]>.5 and 0<gap<=20 and abs(env.speed[j]-60)<1e-6:
                    steps=gap/(20/6)
                    if abs(steps-round(steps))<1e-3 and ed[i,j,6]*1200>gap*3:
                        a[i]=2;break
    return a

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(stage='development only',fleet=20,validation_seeds=list(range(73000000,73000020)),
                  periods=[0,20,40,60],catch=[False,True],
                  additions='Public simulation clock; periodic batching; disclosed deterministic catch-up heuristic',
                  information='No unreleased request access; waiting feasible only from own revealed deadline',
                  controls='Every batching period tested with and without relational catch-up; no superiority claim from selection')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    sources=p.SOURCES+['develop_temporal_coordination.py']
    (OUT/'source_hashes.json').write_text(json.dumps({f:hashlib.sha256((p.ROOT/f).read_bytes()).hexdigest() for f in sources},indent=2))
    rows=[];summary=[]
    for period in protocol['periods']:
        for catch in protocol['catch']:
            selected=[]
            for seed in protocol['validation_seeds']:
                env=p.make_factory({})(20,seed);score=0;waiting=0
                while not env.done:
                    a=action(env,period,catch)
                    waiting+=int(((a==0)&(env.action_mask()[:,1:].any(-1))).sum())*10
                    _,reward,_,info=env.step(a);score+=reward.sum()
                assert abs(score-(200*info['completed']-info['cost']))<1e-5
                row=dict(period=period,catch=int(catch),instance_seed=seed,objective=float(score),fuel_liters=env.fuel_liters,completion=env.completed.mean(),late=env.late,waiting_vehicle_minutes=waiting)
                rows.append(row);selected.append(row)
            s=dict(period=period,catch=int(catch),objective=np.mean([x['objective'] for x in selected]),completion=np.mean([x['completion'] for x in selected]),late=np.mean([x['late'] for x in selected]))
            summary.append(s);r.save_csv(OUT/'raw_validation.csv',rows);r.save_csv(OUT/'summary.csv',summary)
            print(json.dumps(s),flush=True)

if __name__=='__main__':main()
