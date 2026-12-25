"""Canonical, resumable KBS suite with SI-consistent fuel (version SI-1).

Fixed 100-episode stopping; five training seeds, twenty common test seeds.
The legacy index-model outputs are never overwritten or loaded.
"""
import argparse,csv,hashlib,json,random,shutil,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import run_network_experiments as runner
import run_remaining_kbs as scenarios
from physical_arc_simulator import PhysicalArcSimulator
from physical_fuel import nominal_parameters

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_kbs_physical'
METHODS=['idqn','vdn','qmix','mappo','centralized','distance_ppo','stage_ppo','relation_ppo']
CONFIGS={**{'main_'+m:{'method':m} for m in METHODS},**scenarios.CONFIGS,
         'fuel_weight_low':{'fuel_cost_per_l':.05},'fuel_weight_high':{'fuel_cost_per_l':.2}}
SOURCES=['arc_simulator.py','physical_arc_simulator.py','physical_fuel.py','run_physical_kbs.py','run_network_experiments.py','run_remaining_kbs.py','network_env.py','network_routes.py','final_main_experiments.py','train.py','network_data/Arc.csv']

def make_factory(cfg):
    scenarios.ArcSimulator=PhysicalArcSimulator
    base=scenarios.factory(cfg)
    def create(n=20,seed=0):
        env=base(n,seed);env.fuel_cost_per_l=cfg.get('fuel_cost_per_l',.1)
        return env
    return create

def evaluate(kind,model,seed,args,seconds,out,base,tests,tag='test'):
    rows=[]
    for test in range(tests):
        env=runner.ArcSimulator(args.fleet,base+test);done=False;policy_time=0.;input_time=0.;calls=0;score=0.
        instance={'requests':env.requests,'tare_kg':getattr(env,'tare_kg',np.full(env.n,45000.)).tolist(),'max_speed_kmh':getattr(env,'max_speed_kmh',np.full(env.n,100.)).tolist(),'arc_ids':[a[0] for a in env.scenario.arcs]}
        if hasattr(env,'assignment_plan'):instance['assignment_plan']=env.assignment_plan
        (out/('%s_instance_%d.json'%(tag,test))).write_text(json.dumps(instance,indent=2))
        while not done:
            start=time.perf_counter();state=runner.inputs(env,kind);input_time+=time.perf_counter()-start
            start=time.perf_counter();action=runner.choose(model,state);policy_time+=time.perf_counter()-start;calls+=1
            _,reward,done,info=env.step(action.numpy());score+=float(reward.sum())
        objective=200*info['completed']-info['cost']
        assert abs(score-objective)<1e-5,'Cost/reward ledger mismatch'
        assert abs(env.fuel_liters-env.engine_liters-env.drag_liters-env.rolling_liters)<1e-7
        row={'setting':args.scenario,'method':kind,'training_seed':seed,'test_id':test,'instance_seed':base+test,'objective':objective,'cost':info['cost'],'fuel_cost':env.fuel_cost_per_l*env.fuel_liters,'fuel_liters':env.fuel_liters,'fuel_saving':info['saving'],'fuel_saving_liters':env.saved_liters,'engine_liters':env.engine_liters,'drag_liters':env.drag_liters,'rolling_liters':env.rolling_liters,'completion_rate':info['completed']/args.fleet,'late':info['late'],'inference_ms':policy_time*1000/calls,'graph_input_ms':input_time*1000/calls,'full_decision_ms':(policy_time+input_time)*1000/calls,'training_seconds':seconds}
        row['fuel_saving_rate']=env.saved_liters/max(env.saved_liters+env.fuel_liters,1e-12)
        row['objective_per_truck']=objective/args.fleet
        for size in range(2,args.fleet+1):row['vehicle_steps_size_%d'%size]=env.size_counts.get(size,0)
        rows.append(row)
    runner.save_csv(out/('%s_%d_%s.csv'%(kind,seed,tag)),rows)
    return rows

def numeric_rows(path):
    with path.open() as stream:rows=list(csv.DictReader(stream))
    for row in rows:
        for k in row:
            if k not in ('setting','method'):row[k]=float(row[k])
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--settings',default=','.join(CONFIGS));parser.add_argument('--episodes',type=int,default=100);parser.add_argument('--seeds',type=int,default=5);parser.add_argument('--tests',type=int,default=20);opt=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for name in opt.settings.split(','):
        cfg=CONFIGS[name];kind=cfg.get('method','relation_ppo');out=OUT/name;out.mkdir(exist_ok=True)
        args=SimpleNamespace(fleet=cfg.get('fleet',20),episodes=opt.episodes,seeds=opt.seeds,tests=opt.tests,gamma=1.,shaping=cfg.get('shaping',1.),test_seed_base=60000000,validation_seed_base=61000000,validation_tests=5,scenario=name,scenario_config=cfg,method=kind,physical_version='SI-1',fuel_cost_per_l=cfg.get('fuel_cost_per_l',.1),fuel_parameters=nominal_parameters(),stopping_rule='fixed episode budget; no validation/test-based model selection')
        protocol=vars(args)
        if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==protocol,'Protocol mismatch'
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
        hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
        if (out/'source_hashes.json').exists():assert json.loads((out/'source_hashes.json').read_text())==hashes,'Source changed: use a new version/output'
        (out/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
        source_out=out/'source';source_out.mkdir(exist_ok=True)
        for p in SOURCES:
            target=source_out/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
        runner.ArcSimulator=make_factory(cfg);runner.INFO_MODE=cfg.get('information')
        all_rows=[];validation=[]
        for seed in range(opt.seeds):
            checkpoint=out/('%s_%d.pt'%(kind,seed));testfile=out/('%s_%d_test.csv'%(kind,seed));valfile=out/('%s_%d_validation.csv'%(kind,seed))
            if checkpoint.exists():
                data=torch.load(checkpoint,weights_only=False);model=runner.model_for(kind,args.fleet);model.load_state_dict(data['model']);seconds=data['training_seconds']
            else:model,seconds=runner.train_model(kind,seed,args,out)
            model.eval()
            rows=numeric_rows(testfile) if testfile.exists() else evaluate(kind,model,seed,args,seconds,out,args.test_seed_base,args.tests)
            assert len(rows)==args.tests
            all_rows+=rows;runner.save_csv(out/'raw_metrics.csv',all_rows)
            vals=numeric_rows(valfile) if valfile.exists() else evaluate(kind,model,seed,args,seconds,out,args.validation_seed_base,args.validation_tests,'validation')
            assert len(vals)==args.validation_tests
            validation+=vals;runner.save_csv(out/'validation_metrics.csv',validation)
            print('SI-1 completed',name,'seed',seed,flush=True)
        summary={'setting':name,'method':kind,'training_seeds':opt.seeds,'tests_per_seed':opt.tests}
        for metric in ('objective','objective_per_truck','cost','fuel_cost','fuel_liters','fuel_saving','fuel_saving_liters','fuel_saving_rate','completion_rate','late','inference_ms','graph_input_ms','full_decision_ms','training_seconds'):
            means=np.array([np.mean([r[metric] for r in all_rows if r['training_seed']==s]) for s in range(opt.seeds)])
            summary[metric+'_mean']=float(means.mean());summary[metric+'_seed_std']=float(means.std(ddof=1))
        runner.save_csv(out/'summary.csv',[summary]);(out/'COMPLETE.json').write_text(json.dumps({'test_records':len(all_rows),'validation_records':len(validation),'models':opt.seeds,'physical_version':'SI-1'},indent=2))
        print('SI-1 SETTING COMPLETE',name,summary,flush=True)

if __name__=='__main__':main()
