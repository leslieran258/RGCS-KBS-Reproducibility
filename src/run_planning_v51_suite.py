"""Fresh frozen V5.1 confirmation/operational suites; no development-row reuse."""
import argparse,csv,hashlib,json,shutil,time
import numpy as np
import run_physical_kbs as p
import improve_si4_credit as s
from multi_od_extension import OriginalFactory,factory,CASES as OD
from relational_planning_v51 import Policy,WithoutCohortPolicy
from relational_planning_v4 import Policy as V4
from relational_rollout_si6_fast import Policy as Old
from learning_development_rules import choose
from run_planning_kbs_full import CONFIGS,SOURCES

METHODS=['v51_relation','v51_central','v51_without_cohort','v4_relation','v3_relation','solo_cost','speed60','speed80','speed100','deadline','batch40','cost_aware_batch']
def cases(stage):
    if stage=='confirmation':
        original={**s.CASES,'deadlines_tight':{'slack':30},'truck_heterogeneous':{'truck_heterogeneous':True},'cap_20':{'cap':20},'bursty':{'bursty':True},'demand_low':{'arrival_interval':30},'demand_high':{'arrival_interval':0}}
        return [(n,f,k,c,make,390000000+fi*2000000+ci*100000) for fi,n in enumerate([20,60]) for ci,(f,k,c,make) in enumerate([(f,k,c,m) for f,d,m in [('original',original,OriginalFactory),('multi_od',OD,factory)] for k,c in d.items()])]
    configs={**CONFIGS,'fleet60':{'fleet':60},'fleet60_unbounded':{'fleet':60,'cap':60},'fleet100_unbounded':{'fleet':100,'cap':100},'fleet200_unbounded':{'fleet':200,'cap':200}}
    return [(c.get('fleet',20),'operational',k,c,p.make_factory,410000000+i*100000) for i,(k,c) in enumerate(configs.items())]

def controller(method):
    if method=='v51_without_cohort':return WithoutCohortPolicy('relation_rollout')
    if method.startswith('v51_'):return Policy('relation_rollout' if method=='v51_relation' else 'central_rollout')
    if method=='v4_relation':return V4('relation_rollout')
    if method in ['v3_relation','solo_cost']:return Old('relation_rollout' if method=='v3_relation' else method)
    return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['confirmation','operational'],required=True);ap.add_argument('--replay',action='store_true');args=ap.parse_args()
    stage=args.stage;root=p.ROOT/('results_planning_v51_'+stage);root.mkdir(exist_ok=True)
    if stage=='operational':assert json.loads((p.ROOT/'results_planning_v51_confirmation'/'CONFIRMATION_REVIEW.json').read_text())['expansion_allowed']
    configs=cases(stage);tests=20;expected=len(configs)*tests*len(METHODS)
    protocol=dict(candidate='Frozen V5.1 finite-batch baseline-protected relational cohort planner',stage=stage,tests_per_setting=tests,settings=[dict(fleet=n,family=f,setting=k,config=c,seed_base=b) for n,f,k,c,_,b in configs],methods=METHODS,budget=512,expected_records=expected,qualification='No tuning on these fresh cases; all cases/seeds/losses retained. Finite public one-job-per-truck batch ONLY; no continuous-arrival guarantee. Total local-ranking computations are additional to the full-score budget. V3/V4 are historical candidates, not claimed as external SOTA.')
    names=list(dict.fromkeys(SOURCES+['relational_planning_v5.py','validate_planning_v5.py','relational_planning_v4.py','relational_planning_v51.py','planning_relation_ablation.py','multi_od_extension.py','improve_si4_credit.py','run_planning_v51_suite.py','review_planning_v51_confirmation.py']))
    hashes={n:hashlib.sha256((p.ROOT/n).read_bytes()).hexdigest() for n in names}
    # Verify the accepted candidate against its development snapshot.
    accepted=json.loads((p.ROOT/'results_planning_v51_development'/'source_hashes.json').read_text())
    for n,h in accepted.items():assert hashlib.sha256((p.ROOT/n).read_bytes()).hexdigest()==h,n
    for name,data in [('protocol.json',protocol),('source_hashes.json',hashes)]:
        target=root/name
        if target.exists():assert json.loads(target.read_text())==data
        else:target.write_text(json.dumps(data,indent=2))
    for n,h in hashes.items():
        dst=root/'source'/n;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(p.ROOT/n,dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==h
    raw=root/'raw_test.csv';rows=list(csv.DictReader(raw.open())) if raw.exists() else [];done={(int(r['fleet']),r['family'],r['setting'],r['method'],int(r['instance_seed'])):r for r in rows}
    for fleet,family,setting,cfg,make,base in configs:
        for test in range(tests):
            seed=base+test
            for method in METHODS:
                key=(fleet,family,setting,method,seed)
                if key in done and not args.replay:continue
                env=make(cfg)(fleet,seed);folder=root/'instances';folder.mkdir(exist_ok=True);target=folder/f'{fleet}_{family}_{setting}_{test}.json'
                instance=dict(requests=env.requests,tare_kg=getattr(env,'tare_kg',np.full(env.n,45000.)).tolist(),max_speed_kmh=getattr(env,'max_speed_kmh',np.full(env.n,100.)).tolist(),arcs=env.scenario.arcs,assignment=getattr(env,'assignment_plan',None))
                if target.exists():assert json.loads(target.read_text())==json.loads(json.dumps(instance))
                else:target.write_text(json.dumps(instance,indent=2))
                policy=controller(method);rng=np.random.default_rng(seed);value=0.;seconds=0.;calls=0;prefix=None;prediction=None
                while not env.done:
                    prior=len(policy.logs) if policy else 0;start=time.perf_counter();a=policy.action(env) if policy else choose(env,method,rng);seconds+=time.perf_counter()-start;calls+=1
                    if policy and method.startswith('v51_') and len(policy.logs)>prior and policy.logs[-1].get('phase')=='fully revealed finite batch planning':prefix=value;prediction=policy.logs[-1]['predicted_remaining_reward']
                    _,reward,_,info=env.step(a);value+=float(reward.sum())
                assert abs(value-(200*info['completed']-info['cost']))<1e-5
                assert abs(env.fuel_liters-env.engine_liters-env.drag_liters-env.rolling_liters)<1e-7
                if prediction is not None:assert abs(value-prefix-prediction)<1e-5,(key,'prediction')
                if policy:assert all(x['candidate_evaluations']<=512 for x in policy.logs)
                row=dict(fleet=fleet,family=family,setting=setting,method=method,instance_seed=seed,objective=value,cost=info['cost'],completion=info['completed']/fleet,late=env.late,fuel_liters=env.fuel_liters,saved_liters=env.saved_liters,decision_ms=seconds*1000/calls,size_counts=json.dumps(env.size_counts,sort_keys=True),candidate_evaluations=sum(x['candidate_evaluations'] for x in policy.logs) if policy else 0,group_surrogate_evaluations=sum(x.get('group_surrogate_evaluations',0) for x in policy.logs) if policy else 0)
                if args.replay:
                    assert key in done
                    for metric in ['objective','cost','completion','late','fuel_liters','saved_liters','candidate_evaluations','group_surrogate_evaluations']:assert abs(float(row[metric])-float(done[key][metric]))<1e-5,(key,metric)
                    assert json.loads(row['size_counts'])==json.loads(done[key]['size_counts'])
                else:
                    rows.append(row);p.runner.save_csv(raw,rows);done[key]=row
                    if policy:
                        logs=root/'planning_logs';logs.mkdir(exist_ok=True);(logs/f'{fleet}_{family}_{setting}_{method}_{test}.json').write_text(json.dumps(policy.logs,indent=2))
            if not args.replay:
                baseline=float(done[(fleet,family,setting,'cost_aware_batch',seed)]['objective'])
                for method in METHODS[:3]:assert float(done[(fleet,family,setting,method,seed)]['objective'])>=baseline-1e-5
            print('replayed' if args.replay else 'saved',stage,fleet,family,setting,test,flush=True)
        (root/f'{fleet}_{family}_{setting}_{"REPLAY" if args.replay else "COMPLETE"}.json').write_text(json.dumps(dict(instances=tests,records=tests*len(METHODS))))
    assert len(rows)==expected
    (root/('REPLAY_VERIFIED.json' if args.replay else 'COMPLETE.json')).write_text(json.dumps(dict(records=expected,instances=len(configs)*tests,all_losses_preserved=True),indent=2))
if __name__=='__main__':main()
