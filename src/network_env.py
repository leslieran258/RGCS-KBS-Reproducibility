"""Arc.csv-based fixed-route multi-OD scenario generator."""
import json, random
from pathlib import Path
from network_routes import load_arcs, shortest_route, overlap_ratio

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'network_benchmark_config.json').read_text())

class FixedRouteScenario:
    def __init__(self, seed=0, od_pairs=None):
        self.rng=random.Random(seed); self.arcs=load_arcs(); self.od_pairs=od_pairs or [tuple(x) for x in CFG['od_pairs']]
        self.routes={od:shortest_route(*od,self.arcs) for od in self.od_pairs}
    def request(self, request_id, now=0):
        od=self.rng.choice(self.od_pairs); route,km=self.routes[od]
        return {'id':request_id,'origin':od[0],'destination':od[1],'route_arcs':route,'route_km':km,'release_min':now,'deadline_min':now+int(km/60*60)+self.rng.randint(60,180),'load_kg':self.rng.randint(10000,30000)}
    def relation(self, req_a, req_b):
        return {'route_overlap':overlap_ratio(req_a['route_arcs'],req_b['route_arcs']),'same_origin':float(req_a['origin']==req_b['origin'])}

if __name__=='__main__':
    s=FixedRouteScenario(7); r=[s.request(i) for i in range(4)]
    print(json.dumps({'requests':r,'relation_0_1':s.relation(r[0],r[1])},indent=2))
