"""Fixed Lmax=3 re-evaluation of manuscript settings, no retuning of V5.1."""
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import run_physical_kbs as p
from run_planning_v51_suite import cases
from planning_v51_knowledge_ablation import Policy
from relational_planning_v51 import Policy as Canonical
from learning_development_rules import choose

ROOT = p.ROOT/'results_planning_cap3'
MODES = ['distance', 'stage', 'full']
RULES = ['batch40', 'cost_aware_batch', 'deadline', 'speed60', 'speed80', 'speed100']
METRICS = ['objective', 'cost', 'completion', 'late', 'fuel_liters', 'saved_liters',
           'candidate_evaluations', 'group_surrogate_evaluations']


def settings():
    selected = []
    for suite in ['confirmation', 'operational']:
        for n, family, label, cfg, _, base in cases(suite):
            if suite == 'confirmation' and (n != 20 or label == 'cap_20'):
                continue
            if suite == 'operational' and (n == 60 or 'unbounded' in label or label == 'cap_3'):
                continue
            selected.append(dict(suite=suite, fleet=n, family=family, setting=label,
                                 config={**cfg, 'cap':3}, original_config=cfg, seed_base=base))
    nominal = ['main', 'fleet_50', 'fleet_100', 'fleet_200']
    return sorted(selected, key=lambda s: (0 if s['suite']=='operational' and s['setting'] in nominal else 1,
                                          s['fleet'], s['suite'], s['family'], s['setting']))


def factory(s):
    if s['family'] == 'multi_od':
        from multi_od_extension import factory as make
    else:
        make = p.make_factory
    return make(s['config'])(s['fleet'], s['seed'])


def instance(env):
    return dict(requests=env.requests, tare_kg=getattr(env,'tare_kg',np.full(env.n,45000.)).tolist(),
                max_speed_kmh=getattr(env,'max_speed_kmh',np.full(env.n,100.)).tolist(),
                arcs=env.scenario.arcs, assignment=getattr(env,'assignment_plan',None))


def run_once(s, method, canonical=False):
    env = factory(s)
    assert env.cap == 3
    policy = (Canonical('relation_rollout',512) if canonical else Policy(method,512)) if method in MODES else None
    rng = np.random.default_rng(s['seed'])
    score = 0.
    prefix = prediction = None
    while not env.done:
        prior = len(policy.logs) if policy else 0
        action = policy.action(env) if policy else choose(env,method,rng)
        if policy and len(policy.logs)>prior and policy.logs[-1]['phase']=='fully revealed finite batch planning':
            prefix = score
            prediction = policy.logs[-1]['predicted_remaining_reward']
        _,reward,_,info = env.step(action)
        score += float(reward.sum())
    assert abs(score-(200*info['completed']-info['cost']))<1e-5
    assert abs(env.fuel_liters-env.engine_liters-env.drag_liters-env.rolling_liters)<1e-7
    assert all(int(k)<=3 for k in env.size_counts)
    if prediction is not None:
        assert abs(score-prefix-prediction)<1e-5
    logs = policy.logs if policy else []
    assert all(x['candidate_evaluations']<=512 for x in logs)
    row = dict(method=method, capacity=3, objective=score, cost=info['cost'],
               completion=info['completed']/env.n, late=env.late, fuel_liters=env.fuel_liters,
               saved_liters=env.saved_liters, size_counts=json.dumps(env.size_counts,sort_keys=True),
               candidate_evaluations=sum(x['candidate_evaluations'] for x in logs),
               group_surrogate_evaluations=sum(x.get('group_surrogate_evaluations',0) for x in logs))
    return row, logs


def same(a,b):
    for metric in METRICS:
        assert abs(float(a[metric])-float(b[metric]))<1e-5,(metric,a,b)
    assert json.loads(a['size_counts'])==json.loads(b['size_counts'])


def evaluate(s):
    env = factory(s)
    original = p.ROOT/('results_planning_v51_'+s['suite'])/'instances'/f"{s['fleet']}_{s['family']}_{s['setting']}_{s['seed']-s['seed_base']}.json"
    assert json.loads(original.read_text())==json.loads(json.dumps(instance(env)))
    rows,logs = [],{}
    for method in MODES+RULES:
        row,log = run_once(s,method)
        # Full's second evaluation uses the canonical frozen main implementation.
        replay,_ = run_once(s,method,canonical=method=='full')
        same(row,replay)
        rows.append(dict(suite=s['suite'],fleet=s['fleet'],family=s['family'],setting=s['setting'],instance_seed=s['seed'],**row))
        if log: logs[method]=log
    baseline = next(x['objective'] for x in rows if x['method']=='cost_aware_batch')
    assert all(x['objective']>=baseline-1e-5 for x in rows if x['method'] in MODES)
    return rows,logs,instance(env)


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temp.replace(path)


def main():
    ROOT.mkdir(exist_ok=True)
    selected=settings()
    assert len(selected)==39, len(selected)
    expected=len(selected)*20*len(MODES+RULES)
    names=list(json.loads((p.ROOT/'results_planning_v51_operational/source_hashes.json').read_text()))+[
        'planning_v51_knowledge_ablation.py',Path(__file__).name]
    hashes={n:hashlib.sha256((p.ROOT/n).read_bytes()).hexdigest() for n in names}
    # Require all pre-existing scientific source files to remain frozen.
    frozen=json.loads((p.ROOT/'results_planning_v51_operational/source_hashes.json').read_text())
    for n,h in frozen.items(): assert hashes[n]==h,n
    old_ablation=json.loads((p.ROOT/'results_planning_v51_knowledge_ablation/source_hashes.json').read_text())
    assert hashes['planning_v51_knowledge_ablation.py']==old_ablation['planning_v51_knowledge_ablation.py']
    protocol=dict(capacity=3,budget=512,methods=MODES+RULES,settings=selected,instances=len(selected)*20,
                  records=expected,tests_per_condition=20,workers=4,
                  qualification='Fixed capacity three for every new row. Existing request/network definitions and seeds '
                  'retained, capacity-only sensitivity blocks removed, no 60-truck historical cases. '
                  'Every result independently rerun; full rerun uses canonical frozen V5.1. '
                  'This is re-evaluation of existing test instances, not new independent confirmation. '
                  'No learned controls or capacity-five timing reused as capacity-three evidence.')
    for name,value in [('protocol.json',protocol),('source_hashes.json',hashes)]:
        target=ROOT/name
        if target.exists(): assert json.loads(target.read_text())==value
        else: atomic_json(target,value)
    for n,h in hashes.items():
        dest=ROOT/'source'/n
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists(): shutil.copy2(p.ROOT/n,dest)
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==h
    atomic_json(ROOT/'environment.json',dict(python=sys.version,executable=sys.executable,numpy=np.__version__,
                platform=platform.platform(),OMP_NUM_THREADS=os.getenv('OMP_NUM_THREADS'),MKL_NUM_THREADS=os.getenv('MKL_NUM_THREADS')))
    raw=ROOT/'raw_test.csv'
    rows=list(csv.DictReader(raw.open())) if raw.exists() else []
    done={(r['suite'],int(r['fleet']),r['family'],r['setting'],int(r['instance_seed'])) for r in rows}
    for key in done:
        matched=[r for r in rows if (r['suite'],int(r['fleet']),r['family'],r['setting'],int(r['instance_seed']))==key]
        assert {r['method'] for r in matched}==set(MODES+RULES)
        assert (ROOT/'replay_checks'/('_'.join(map(str,key))+'.json')).exists()
    tasks=[dict(s,seed=s['seed_base']+i) for s in selected for i in range(20)
           if (s['suite'],s['fleet'],s['family'],s['setting'],s['seed_base']+i) not in done]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures=[executor.submit(evaluate,s) for s in tasks]
        for future in as_completed(futures):
            new,logs,inst=future.result()
            x=new[0]
            key='_'.join(map(str,[x['suite'],x['fleet'],x['family'],x['setting'],x['instance_seed']]))
            atomic_json(ROOT/'instances'/f'{key}.json',dict(capacity=3,**inst))
            for mode,log in logs.items(): atomic_json(ROOT/'planning_logs'/f'{key}_{mode}.json',log)
            atomic_json(ROOT/'replay_checks'/f'{key}.json',dict(methods=MODES+RULES,capacity=3,
                        independent_rerun=True,original_request_identity=True,canonical_full_identity=True))
            rows.extend(new)
            rows.sort(key=lambda r:(r['suite'],int(r['fleet']),r['family'],r['setting'],int(r['instance_seed']),r['method']))
            temp=raw.with_suffix('.csv.tmp')
            p.runner.save_csv(temp,rows)
            temp.replace(raw)
            print(f"verified {len(rows)}/{expected} rows ({len(rows)//9}/{len(selected)*20} instances): {key}; {time.perf_counter()-start:.1f}s",flush=True)
    assert len(rows)==expected
    final=dict(records=expected,instances=len(selected)*20,capacity=3,all_rows_independently_rerun=True,
               canonical_full_identity_verified=True,original_request_identity_verified=True)
    atomic_json(ROOT/'COMPLETE.json',final)
    atomic_json(ROOT/'REPLAY_VERIFIED.json',final)


if __name__=='__main__': main()
