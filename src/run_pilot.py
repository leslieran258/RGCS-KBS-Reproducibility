"""Paired small online pilot; immutable output directory and independent replay."""
import argparse, copy, csv, hashlib, json, time
from pathlib import Path
import numpy as np
from online_core import *
from incremental_rgcs import OnlinePolicy
from verify_online import assert_score_match

METHODS=('speed60','cost_aware_batch','online_no_cohort','online_distance','online_stage','online_full')

def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,
                              default=lambda x: x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def ledger(env, reward, waits):
    completed=int(env.completed.sum())
    result=dict(J=reward,completed=completed,n=env.n,late=env.late,
                fuel_liters=env.fuel_liters,saved_liters=env.saved_liters,
                waiting_vehicle_minutes=waits,finish_min=env.time,
                total_cost=env.total_cost,completion_times=env.completion_times,
                platoon_vehicle_steps=env.size_counts)
    assert abs(reward-(200*completed-env.total_cost))<1e-7
    assert abs(env.fuel_liters-env.engine_liters-env.drag_liters-env.rolling_liters)<1e-7
    assert max(env.size_counts,default=1)<=3
    return result

def replay(requests, seed, waiting_cost, steps):
    env=make_env(len(requests),seed,requests=requests,waiting_cost=waiting_cost)
    reward=0.;waits=0
    for row in steps:
        assert env.time==row['time'] and not env.done
        actions=np.asarray(row['actions'],dtype=int)
        expected_active=[i for i,r in enumerate(env.requests) if r['release_min']<=env.time and not env.completed[i]]
        assert expected_active==row['active_ids']
        assert all(env.action_mask()[i,a] for i,a in enumerate(actions))
        waits+=10*sum(actions[i]==0 for i in expected_active)
        _,r,_,_=env.step(actions);reward+=float(r.sum())
        assert abs(reward-row['cumulative_J'])<1e-8
        assert env.index.tolist()==row['index_after']
        assert np.allclose(env.offset,row['offset_after'],atol=1e-10,rtol=0)
        assert env.completed.tolist()==row['completed_after']
    assert env.done
    return ledger(env,reward,waits)

def run_case(spec, method, out, budget):
    env=make_env(spec['n'],spec['seed'],requests=spec['requests'],waiting_cost=spec['waiting_cost'])
    policy=None
    if method.startswith('online_'):
        mode=method.removeprefix('online_')
        policy=OnlinePolicy('full' if mode=='no_cohort' else mode,budget,mode!='no_cohort')
    reward=0.;waits=0;steps=[];forecast_checks=[]
    start=time.perf_counter()
    while not env.done:
        view=VisibleState(env)
        if policy:
            chosen=policy.action(view)
            # Check each release event and sampled quiet ticks against physical
            # closed continuation, using active-only requests (no future demand).
            if view.n and (policy.logs[-1]['new_ids'] or int(env.time)%100==0):
                p=policy.last_problem
                indices=[p.options[k].index(policy.plan[g][0]) for k,g in enumerate(view.global_ids)]
                # Verification is outside search; record its extra query separately.
                before=p.evaluations
                error=assert_score_match(p,indices)
                assert p.evaluations==before, 'Selected plan must already be scored'
                forecast_checks.append(dict(time=env.time,abs_error=error))
        elif method=='speed60': chosen={g:1 for g in view.global_ids}
        else:
            chosen={g:adaptive_action(view,k,remaining(view,k),view.time,view.departed[k],5)
                    for k,g in enumerate(view.global_ids)}
        actions=physical_action(env,chosen)
        row=dict(time=env.time,active_ids=list(view.global_ids),actions=actions.tolist())
        waits+=10*sum(actions[g]==0 for g in view.global_ids)
        _,r,_,_=env.step(actions);reward+=float(r.sum())
        row.update(cumulative_J=reward,index_after=env.index.tolist(),offset_after=env.offset.tolist(),
                   completed_after=env.completed.tolist())
        steps.append(row)
    result=ledger(env,reward,waits)
    result.update(case=spec['name'],method=method,seed=spec['seed'],
                  wall_seconds=time.perf_counter()-start,waiting_cost=spec['waiting_cost'],
                  events=len(policy.logs) if policy else 0,
                  full_queries=policy.total_queries if policy else 0,
                  surrogate_calls=sum(x['group_surrogate_calls'] for x in policy.logs) if policy else 0,
                  planning_seconds=sum(x['planning_seconds'] for x in policy.logs) if policy else 0,
                  max_event_seconds=max((x['planning_seconds'] for x in policy.logs),default=0) if policy else 0,
                  forecast_checks=len(forecast_checks),
                  max_forecast_error=max((x['abs_error'] for x in forecast_checks),default=0))
    replayed=replay(spec['requests'],spec['seed'],spec['waiting_cost'],steps)
    for key in ('J','fuel_liters','waiting_vehicle_minutes','completed','late','total_cost'):
        assert abs(replayed[key]-result[key])<1e-8
    result['replay_passed']=True
    folder=out/spec['name']/method
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/'metrics.json',result)
    dump(folder/'actions_and_states.json',steps)
    dump(folder/'events_and_profiles.json',policy.logs if policy else [])
    dump(folder/'forecast_verification.json',forecast_checks)
    return result

def specifications():
    specs=[]
    for n in (4,8):
        for seed in (19001901,19001902):
            env=make_env(n,seed)
            specs.append(dict(name=f'uniform_n{n}_s{seed}',n=n,seed=seed,
                              waiting_cost=0.,requests=env.requests))
    # Deliberate deterministic boundary stress cases, not random draws and not
    # included in estimates for the uniform population.
    for wait in (0.,.03):
        env=make_env(8,19001903)
        for i,r in enumerate(env.requests):
            if i%4==0:continue
            slack=r['deadline_min']-r['release_min']-r['route_km']
            release=10 if i in (1,2) else 1440 if i in (6,7) else 1430
            r['release_min']=release;r['deadline_min']=release+r['route_km']+slack
        specs.append(dict(name=f'boundary_n8_wait{wait}',n=8,seed=19001903,
                          waiting_cost=wait,requests=env.requests))
    return specs

def summarize(rows,out):
    keys=[k for k,v in rows[0].items() if not isinstance(v,dict)]
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        writer.writerows({k:r[k] for k in keys} for r in rows)
    dump(out/'summary.json',rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='pilot_b48')
    parser.add_argument('--budget',type=int,default=48)
    parser.add_argument('--limit-cases',type=int)
    args=parser.parse_args()
    out=ROOT/'results'/args.name;out.mkdir(parents=True,exist_ok=False)
    specs=specifications()
    if args.limit_cases:specs=specs[:args.limit_cases]
    dump(out/'instances.json',specs)
    dump(out/'protocol.json',dict(arrival_end=ARRIVAL_END,service_horizon=PUBLIC_HORIZON,
         public_route_bound_km=PUBLIC_ROUTE_BOUND,cap=3,event_budget=args.budget,
         episode_budget=None,decision_interval=10,methods=METHODS,
         distribution='Time-0 IDs (i%4==0) preserved; other releases iid uniform {10,20,...,1440}.',
         boundary_cases='Explicit boundary stress, not samples from the iid distribution.',
         guarantee='Per-event active-only score >= extended residual incumbent; no episode baseline bound.'))
    rows=[]
    for spec in specs:
        for method in METHODS:
            result=run_case(spec,method,out,args.budget);rows.append(result)
            summarize(rows,out)
            print(json.dumps({k:result[k] for k in ('case','method','J','completed','late','full_queries','wall_seconds')}) ,flush=True)
    print('ALL PAIRED RUNS AND ACTION REPLAYS PASSED',flush=True)
