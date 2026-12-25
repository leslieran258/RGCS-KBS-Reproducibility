"""Frozen observed-only planning operational suite; historical results untouched."""
import argparse,csv,hashlib,json,shutil,time
import numpy as np
import run_physical_kbs as p
from relational_rollout_si6_fast import Policy
from learning_development_rules import choose

ROOT=p.ROOT
CONFIGS={'main':{},**{k:v for k,v in p.CONFIGS.items() if not k.startswith(('main_','information_','shaping_','radius_','optimization_'))}}
METHODS=['relation_rollout','central_rollout','solo_cost','speed60','speed80','speed100','deadline','batch40','cost_aware_batch']
SOURCES=p.SOURCES+['network_benchmark_config.json','relational_rollout_si6.py','relational_rollout_si6_v2.py','relational_rollout_si6_v3.py','relational_rollout_si6_fast.py','learning_development_rules.py','develop_temporal_coordination.py','run_planning_kbs_full.py']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--settings',default=','.join(CONFIGS));ap.add_argument('--replay',action='store_true');args=ap.parse_args()
    root=ROOT/'results_planning_kbs_full';root.mkdir(exist_ok=True)
    protocol=dict(candidate='SI6 v3 exact-equivalent fast centralized relation-guided rolling planner',tests=20,budget=512,methods=METHODS,settings=CONFIGS,seed_rule='130000000 + configuration_index*100000 + test',stopping='20 instances per setting; all losses retained; no tuning on these tests',qualification='Synthetic fixed-route supplied Arc network; no field calibration or global optimality claim. Learning/shaping/communication experiments retained separately, not claimed as planner components.')
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in SOURCES}
    for name,data in [('protocol.json',protocol),('source_hashes.json',hashes)]:
        target=root/name
        if target.exists():assert json.loads(target.read_text())==data
        else:target.write_text(json.dumps(data,indent=2))
    for n in SOURCES:
        dst=root/'source'/n;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(ROOT/n,dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==hashes[n]
    raw=root/'raw_test.csv';rows=list(csv.DictReader(raw.open())) if raw.exists() else []
    done={(r['setting'],r['method'],int(r['instance_seed'])):r for r in rows}
    selected=args.settings.split(',');assert all(k in CONFIGS for k in selected)
    for k in selected:
        cfg=CONFIGS[k];fleet=cfg.get('fleet',20);make=p.make_factory(cfg)
        for test in range(20):
            seed=130000000+list(CONFIGS).index(k)*100000+test
            for method in METHODS:
                key=(k,method,seed)
                if key in done and not args.replay:continue
                env=make(fleet,seed);folder=root/'instances';folder.mkdir(exist_ok=True)
                instance=dict(requests=env.requests,tare_kg=getattr(env,'tare_kg',np.full(env.n,45000.)).tolist(),max_speed_kmh=getattr(env,'max_speed_kmh',np.full(env.n,100.)).tolist(),arcs=env.scenario.arcs,assignment=getattr(env,'assignment_plan',None))
                dst=folder/f'{k}_{test}.json'
                if dst.exists():assert json.loads(dst.read_text())==json.loads(json.dumps(instance))
                else:dst.write_text(json.dumps(instance,indent=2))
                policy=Policy(method,512) if method in METHODS[:3] else None
                rng=np.random.default_rng(seed);score=0.;elapsed=0.;calls=0
                while not env.done:
                    start=time.perf_counter();action=policy.action(env) if policy else choose(env,method,rng);elapsed+=time.perf_counter()-start;calls+=1
                    _,reward,_,info=env.step(action);score+=float(reward.sum())
                assert abs(score-(200*info['completed']-info['cost']))<1e-5
                assert abs(env.fuel_liters-env.engine_liters-env.drag_liters-env.rolling_liters)<1e-7
                row=dict(setting=k,method=method,instance_seed=seed,fleet=fleet,objective=score,cost=info['cost'],completion=info['completed']/fleet,late=env.late,fuel_liters=env.fuel_liters,saved_liters=env.saved_liters,decision_ms=elapsed*1000/calls,size_counts=json.dumps(env.size_counts,sort_keys=True))
                if args.replay:
                    assert key in done
                    for field in ['objective','cost','completion','late','fuel_liters','saved_liters']:assert abs(float(done[key][field])-float(row[field]))<1e-5,(key,field)
                    assert json.loads(done[key]['size_counts'])==json.loads(row['size_counts'])
                else:
                    rows.append(row);p.runner.save_csv(raw,rows);done[key]=row
                    if policy:
                        logs=root/'planning_logs';logs.mkdir(exist_ok=True);(logs/f'{k}_{method}_{test}.json').write_text(json.dumps(policy.logs,indent=2))
            print('replayed' if args.replay else 'saved',k,test,fleet,flush=True)
        (root/(f'{k}_'+('REPLAY.json' if args.replay else 'COMPLETE.json'))).write_text(json.dumps(dict(instances=20,records=180)))
    if set(selected)==set(CONFIGS):
        assert len(rows)==len(CONFIGS)*180
        (root/('REPLAY_VERIFIED.json' if args.replay else 'COMPLETE.json')).write_text(json.dumps(dict(settings=len(CONFIGS),records=len(rows),all_losses_preserved=True),indent=2))
if __name__=='__main__':main()
