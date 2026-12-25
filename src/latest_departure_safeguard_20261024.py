"""Shared origin latest-departure action mask; no change to SI physics.

Matches the current manuscript and 2026-10-24 audit, not the separate Draft4
fixed80/junction-routing experiment. Soft deadlines remain soft deadlines.
"""
import math
import numpy as np
import run_physical_kbs as physical
from physical_arc_simulator import PhysicalArcSimulator

TICK=10.
EPS=1e-7

def departure_boundary(env,i):
    speeds=env.speeds
    limit=getattr(env,'max_speed_kmh',np.full(env.n,np.inf))[i]
    available=speeds[(speeds>0)&(speeds<=limit+EPS)]
    if not len(available): raise RuntimeError('No admissible positive speed')
    distance=sum(env.length[a] for a in env.requests[i]['route_arcs'][env.index[i]:])-env.offset[i]
    vmax=float(available.max())
    latest=TICK*math.floor((env.horizon-TICK-distance*60/vmax+EPS)/TICK)
    return latest,float(distance),vmax

class SafeguardedPhysicalArcSimulator(PhysicalArcSimulator):
    def action_mask(self):
        mask=super().action_mask()
        for i,r in enumerate(self.requests):
            if self.completed[i] or self.time<r['release_min'] or self.departed[i]: continue
            latest,distance,vmax=departure_boundary(self,i)
            if self.time+EPS>=latest:
                mask[i,0]=False
                positive=(self.speeds>0)&mask[i]
                feasible=np.zeros(len(self.speeds),dtype=bool)
                feasible[positive]=distance*60/self.speeds[positive]<=self.horizon-TICK-self.time+EPS
                mask[i]&=feasible
                if not mask[i].any():
                    raise RuntimeError(f'No feasible safeguarded departure: truck={i}, time={self.time}, latest={latest}, remaining_km={distance}')
        return mask

    def step(self,actions):
        actions=np.asarray(actions,dtype=int)
        if actions.shape!=(self.n,) or not np.all((actions>=0)&(actions<len(self.speeds))): raise ValueError('Invalid action vector')
        mask=self.action_mask()
        if not mask[np.arange(self.n),actions].all(): raise AssertionError('Action violates the shared latest-departure safeguard')
        binding=[]
        for i,r in enumerate(self.requests):
            if self.completed[i] or self.departed[i] or self.time<r['release_min']: continue
            latest,distance,vmax=departure_boundary(self,i)
            if self.time+EPS>=latest:
                assert actions[i]>0 and distance*60/self.speeds[actions[i]]<=self.horizon-TICK-self.time+EPS
                binding.append({'truck':i,'time':self.time,'latest':latest,'speed':float(self.speeds[actions[i]]),'remaining_km':distance})
        self.safeguard_departures.extend(binding)
        return super().step(actions)

def factory(config=None):
    base=physical.make_factory({} if config is None else config)
    def create(n=20,seed=0):
        env=base(n,seed)
        # Preserve every generated request, network, mass, speed limit, cap,
        # fuel conversion and deadline. Only the action interface is replaced.
        env.__class__=SafeguardedPhysicalArcSimulator
        env.safeguard_departures=[]
        return env
    return create
