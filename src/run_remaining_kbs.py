"""Resumable matched-training KBS experiments on the supplied topology.

Existing final outputs are read-only. Every new seed saves its own model,
training trace, instance definitions and test metrics before the next seed.
"""
import argparse, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import run_network_experiments as runner
from arc_simulator import ArcSimulator
from network_routes import shortest_route
from network_env import FixedRouteScenario

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_kbs_retrained'
CONFIGS = {
    'truck_heterogeneous': {'truck_heterogeneous': True},
    'information_global': {'information': 'global'},
    'information_masked': {'information': 'masked'},
    'drag_0.8': {'drag_multiplier': .8},
    'drag_1.2': {'drag_multiplier': 1.2},
    'rolling_0.8': {'rolling_multiplier': .8},
    'rolling_1.2': {'rolling_multiplier': 1.2},
    'shaping_1_matched': {'shaping': 1.0},
    'optimization_matched': {'fleet': 3, 'test_seed_base': 50000000},
    'shaping_0': {'shaping': 0.0},
    'shaping_0.2': {'shaping': 0.2},
    'shaping_2': {'shaping': 2.0},
    'radius_5': {'radius': 5},
    'radius_1000': {'radius': 1000},
    'cap_3': {'cap': 3},
    'cap_unbounded': {'cap': 20},
    'wait_low': {'waiting_cost': .1},
    'wait_medium': {'waiting_cost': .5},
    'demand_low': {'arrival_interval': 30},
    'demand_high': {'arrival_interval': 0},
    'demand_bursty': {'bursty': True},
    'heterogeneous': {'heterogeneous': True},
    'deadlines_tight': {'slack': 30},
    'deadlines_loose': {'slack': 240},
    'fleet_50': {'fleet': 50},
    'fleet_100': {'fleet': 100},
    'fleet_200': {'fleet': 200},
    'speed_fixed_80': {'speeds': [0.,80.,80.,80.]},
    'speed_narrow': {'speeds': [0.,70.,80.,90.]},
    'network_corridor': {'network': 'corridor'},
    'network_medium': {'network': 'medium'},
    'assignment_random': {'assignment': 'random'},
    'assignment_earliest': {'assignment': 'earliest'},
    'assignment_deadline': {'assignment': 'deadline'},
    'assignment_platoon': {'assignment': 'platoon'},
}

def factory(config):
    def make(n=20, seed=0):
        env = ArcSimulator(n, seed, cap=config.get('cap',5), waiting_cost=config.get('waiting_cost',0))
        env.radius = config.get('radius',20)
        env.drag_multiplier=config.get('drag_multiplier',1.)
        env.rolling_multiplier=config.get('rolling_multiplier',1.)
        if 'speeds' in config: env.speeds = np.array(config['speeds'])
        rng = np.random.default_rng(seed)
        if config.get('truck_heterogeneous'):
            env.tare_kg=rng.uniform(40000,50000,n)
            env.max_speed_kmh=rng.choice([80.,100.],n)
        if 'network' in config:
            full=env.scenario.arcs
            if config['network']=='corridor':
                route,_=shortest_route(0,18,full)
                arcs=[a for a in full if a[0] in route]
                nodes=sorted({v for a in arcs for v in a[1:3]})
            else:
                nodes=list(range(13)); arcs=[a for a in full if a[1] in nodes and a[2] in nodes]
            candidates=[]
            for origin in nodes:
                for destination in nodes:
                    if origin==destination:continue
                    try:
                        route,km=shortest_route(origin,destination,arcs)
                    except ValueError:continue
                    if 300<=km<=1100:candidates.append((origin,destination,route,km))
            assert len(candidates)>=4
            chosen=[candidates[j] for j in np.linspace(0,len(candidates)-1,4,dtype=int)]
            env.scenario.arcs=arcs
            for i,r in enumerate(env.requests):
                origin,destination,route,km=chosen[int(rng.integers(4))]
                r.update(origin=origin,destination=destination,route_arcs=route,route_km=km,deadline_min=r['release_min']+km+int(rng.integers(60,181)))
        for i,r in enumerate(env.requests):
            if 'arrival_interval' in config: r['release_min'] = (i%4)*config['arrival_interval']
            if config.get('bursty'): r['release_min'] = 0 if i<n//2 else 180
            if 'slack' in config: r['deadline_min'] = r['release_min'] + r['route_km']/100*60 + config['slack']
            if config.get('heterogeneous'): r['load_kg'] = int(rng.integers(5000,35001))
        if 'assignment' in config:
            # One request per truck, origin-compatible exogenous dispatch.
            # Compare the same request pool, truck origins and availability;
            # no relocation or future arrival is exposed to the actor.
            pool=[dict(r) for r in env.requests]
            available=np.array([(i%4)*10 for i in range(n)],dtype=float)
            origins=[r['origin'] for r in pool]
            idle=set(range(n)); assigned=[None]*n; plan=[]
            for r in sorted(pool,key=lambda x:(x['release_min'],x['id'])):
                eligible=[i for i in sorted(idle) if origins[i]==r['origin']]
                assert eligible
                policy=config['assignment']
                if policy=='random':i=int(rng.choice(eligible))
                elif policy=='earliest':i=min(eligible,key=lambda j:(available[j],j))
                elif policy=='deadline':i=min(eligible,key=lambda j:(abs(r['deadline_min']-(max(available[j],r['release_min'])+r['route_km'])),available[j],j))
                else:
                    def key(j):
                        departure=max(available[j],r['release_min'])
                        peers=[p for p in plan if p['origin']==r['origin'] and p['assigned_min']<=r['release_min']]
                        synergy=sum(len(set(r['route_arcs'])&set(p['route_arcs']))/(1+abs(departure-p['release_min'])) for p in peers)
                        return (-synergy,departure,j)
                    i=min(eligible,key=key)
                assigned[i]=dict(r,release_min=max(r['release_min'],available[i]))
                plan.append(dict(assigned[i],truck=i,assigned_min=r['release_min'],truck_available_min=float(available[i])))
                idle.remove(i)
            env.requests=assigned;env.assignment_plan=plan
        return env
    return make

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--settings',default=','.join(CONFIGS))
    parser.add_argument('--episodes',type=int,default=100)
    parser.add_argument('--seeds',type=int,default=5)
    parser.add_argument('--tests',type=int,default=20)
    opt=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for name in opt.settings.split(','):
        cfg=CONFIGS[name]; out=OUT/name; out.mkdir(exist_ok=True)
        args=SimpleNamespace(fleet=cfg.get('fleet',20),episodes=opt.episodes,seeds=opt.seeds,tests=opt.tests,gamma=1.,shaping=cfg.get('shaping',1.),test_seed_base=cfg.get('test_seed_base',40000000),scenario=name,scenario_config=cfg)
        protocol=vars(args)
        if (out/'protocol.json').exists():
            assert json.loads((out/'protocol.json').read_text())==protocol,'Refusing to mix protocols'
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
        runner.ArcSimulator=factory(cfg)
        runner.INFO_MODE=cfg.get('information')
        rows=[]
        for seed in range(opt.seeds):
            checkpoint=out/('relation_ppo_%d.pt'%seed)
            testfile=out/('relation_ppo_%d_test.csv'%seed)
            if checkpoint.exists() and testfile.exists():
                import csv
                with testfile.open() as f:
                    saved=list(csv.DictReader(f))
                assert len(saved)==opt.tests
                for r in saved:
                    for k in r:
                        if k!='method':r[k]=float(r[k])
                rows+=saved
                print('Reusing verified saved seed',name,seed,flush=True)
            else:
                if checkpoint.exists():
                    data=torch.load(checkpoint,weights_only=False); model=runner.model_for('relation_ppo',args.fleet); model.load_state_dict(data['model']); seconds=data['training_seconds']
                else:model,seconds=runner.train_model('relation_ppo',seed,args,out)
                rows+=runner.evaluate('relation_ppo',model,seed,args,seconds,out)
                print('Completed retraining',name,seed,flush=True)
            runner.save_csv(out/'raw_metrics.csv',rows)
        summary={'setting':name,'training_seeds':opt.seeds,'tests_per_seed':opt.tests}
        for metric in ('objective','cost','fuel_saving','completion_rate','late','inference_ms','training_seconds'):
            means=np.array([np.mean([float(r[metric]) for r in rows if int(r['training_seed'])==s]) for s in range(opt.seeds)])
            summary[metric+'_mean']=float(means.mean()); summary[metric+'_seed_std']=float(means.std(ddof=1))
        runner.save_csv(out/'summary.csv',[summary])
        (out/'COMPLETE.json').write_text(json.dumps({'records':len(rows),'models':opt.seeds,'protocol':protocol},indent=2))
        print('SETTING COMPLETE',name,summary,flush=True)

if __name__=='__main__':main()
