"""Strong rules on EVERY development scenario, never confirmation tuning."""
import json
import numpy as np
import improve_si4_credit as s
from multi_od_extension import CASES as OD_CASES,factory
from develop_temporal_coordination import action as batch

def choose(env,method,rng):
    mask=env.action_mask();o=env.observation();a=np.zeros(env.n,dtype=int)
    if method in ['batch40','cost_aware_batch']:
        period=40 if method=='batch40' or env.waiting_cost==0 else 0
        return batch(env,period,False)
    for i in range(env.n):
        allowed=np.flatnonzero(mask[i]);positive=allowed[allowed>0]
        if method=='random':a[i]=rng.choice(allowed)
        elif len(positive)==0:a[i]=0
        elif method.startswith('speed'):
            target=float(method[5:]);a[i]=min(positive,key=lambda j:abs(env.speeds[j]-target))
        else:
            km=o[i,3]*1200;slack=o[i,4]*1440
            feasible=[j for j in positive if km*60/env.speeds[j]<=slack]
            a[i]=min(feasible) if feasible else positive[-1]
    return a

def main():
    root=s.p.ROOT/'results_learning_development_rules';root.mkdir(exist_ok=True)
    methods=['speed60','speed80','speed100','deadline','random','batch40','cost_aware_batch'];rows=[];summary=[]
    protocol=dict(stage='development controls only',methods=methods,original_base=76000000,multi_od_base=86000000,instances=20,speed_projection='nearest admissible positive physical speed; inactive choose zero',cost_aware_batch='period40 only with zero waiting cost; otherwise no batching, own-deadline speed choice',qualification='Same information and task generators as learned candidates; no journal acceptance claim')
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for family,cases,make,base in [('original',s.CASES,s.p.make_factory,76000000),('multi_od',OD_CASES,factory,86000000)]:
        for setting,cfg in cases.items():
            for method in methods:
                selected=[]
                for test in range(20):
                    env=make(cfg)(20,base+test);rng=np.random.default_rng(70000000+test);score=0.
                    while not env.done:
                        a=choose(env,method,rng);_,reward,_,info=env.step(a);score+=float(reward.sum())
                    assert abs(score-(200*info['completed']-info['cost']))<1e-5
                    row=dict(family=family,setting=setting,method=method,instance_seed=base+test,objective=score,completion=env.completed.mean(),late=env.late,fuel_liters=env.fuel_liters)
                    rows.append(row);selected.append(row)
                rec=dict(family=family,setting=setting,method=method,objective=float(np.mean([x['objective'] for x in selected])),completion=float(np.mean([x['completion'] for x in selected])),late=float(np.mean([x['late'] for x in selected])))
                summary.append(rec);s.r.save_csv(root/'raw_validation.csv',rows);s.r.save_csv(root/'summary.csv',summary)
            print(family,setting,'strong controls saved',flush=True)
    (root/'COMPLETE.json').write_text(json.dumps(dict(records=len(rows),qualification='Development only'),indent=2))

if __name__=='__main__':main()
