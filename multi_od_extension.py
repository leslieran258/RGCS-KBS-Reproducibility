"""Predeclared generalization extension; original four-OD generator untouched."""
from functools import lru_cache
import numpy as np
import run_physical_kbs as p
from network_routes import load_arcs,shortest_route

OriginalFactory=p.make_factory
CASES={
    'od_nominal':{'waiting_cost':0},
    'od_wait_low':{'waiting_cost':.1},
    'od_deadline_mix':{'waiting_cost':.1,'deadline_mix':True},
    'od_heterogeneous':{'waiting_cost':.1,'truck_heterogeneous':True}
}

@lru_cache(None)
def catalogue():
    arcs=load_arcs();nodes=sorted({x for _,u,v,_ in arcs for x in [u,v]});result=[]
    for u in nodes:
        for v in nodes:
            if u==v:continue
            try:route,km=shortest_route(u,v,arcs)
            except ValueError:continue
            if 300<=km<=1100:result.append(dict(origin=u,destination=v,route_arcs=route,route_km=km))
    assert len(result)>4
    return result

def factory(cfg):
    def make(n=20,seed=0):
        # Translate legacy helper's fixed training IDs into a distinct namespace.
        actual_seed=seed+10000000 if 74000000<=seed<75000000 else seed
        env=OriginalFactory(cfg)(n,actual_seed);rng=np.random.default_rng(actual_seed)
        routes=catalogue();requests=[]
        for i in range(n):
            choice=routes[int(rng.integers(len(routes)))];release=(i%4)*10
            refspeed=int(rng.choice([60,80,100])) if cfg.get('deadline_mix') else 60
            slack=int(rng.integers(30,121)) if cfg.get('deadline_mix') else int(rng.integers(60,181))
            requests.append(dict(id=i,origin=choice['origin'],destination=choice['destination'],route_arcs=list(choice['route_arcs']),route_km=choice['route_km'],release_min=release,deadline_min=release+choice['route_km']/refspeed*60+slack,load_kg=int(rng.integers(10000,30001))))
        env.requests=requests;env.actual_instance_seed=actual_seed
        return env
    return make
