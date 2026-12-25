"""Fixed-route arc simulator; distances in km, time in minutes."""
import numpy as np
from network_env import FixedRouteScenario

class ArcSimulator:
    speeds = np.array([0., 60., 80., 100.])
    def __init__(self, n=20, seed=0, horizon=1440, cap=5, waiting_cost=0.):
        self.n=n; self.horizon=horizon; self.cap=cap; self.waiting_cost=waiting_cost
        self.scenario=FixedRouteScenario(seed)
        self.length={a:km for a,u,v,km in self.scenario.arcs}
        self.requests=[self.scenario.request(i, (i%4)*10) for i in range(n)]
        self.index=np.zeros(n,dtype=int); self.offset=np.zeros(n); self.speed=np.zeros(n)
        self.completed=np.zeros(n,dtype=bool); self.departed=np.zeros(n,dtype=bool)
        self.time=0.; self.total_cost=0.; self.saved=0.; self.late=0; self.done=False
        self.size_counts={}; self.completion_times={}
    def observation(self):
        rows=[]
        for i,r in enumerate(self.requests):
            if self.time<r['release_min']:
                # Future requests are not revealed to policy or mixer.
                rows.append([0.]*9)
                continue
            route=r['route_arcs']; idx=self.index[i]
            remaining=0. if self.completed[i] else sum(self.length[a] for a in route[idx:])-self.offset[i]
            arc=-1 if self.completed[i] else route[idx]
            rows.append([arc/82,self.offset[i]/350,self.speed[i]/100,remaining/1200,
                         (r['deadline_min']-self.time)/1440,(r['load_kg']+getattr(self,'tare_kg',np.full(self.n,45000.))[i]-45000)/30000,
                         float(self.departed[i]),float(self.completed[i]),max(0,r['release_min']-self.time)/1440])
        return np.array(rows,dtype=np.float32)
    def step(self, actions):
        if self.done: raise RuntimeError('Episode already terminated')
        actions=np.asarray(actions,dtype=int).copy(); distances=self.speeds[actions]/6
        rewards=np.zeros(self.n); sizes=np.ones(self.n,dtype=int)
        groups={}
        for i,r in enumerate(self.requests):
            if self.completed[i] or self.time<r['release_min']: distances[i]=0; continue
            if self.departed[i] and actions[i]==0: actions[i]=1; distances[i]=10
            if distances[i]>0:
                a=r['route_arcs'][self.index[i]]
                groups.setdefault((a,round(self.offset[i],5),float(self.speeds[actions[i]])),[]).append(i)
        for ids in groups.values():
            for start in range(0,len(ids),self.cap):
                chunk=ids[start:start+self.cap]; sizes[chunk]=len(chunk)
        arc_remaining={i:self.length[r['route_arcs'][self.index[i]]]-self.offset[i] for i,r in enumerate(self.requests) if not self.completed[i]}
        for i,r in enumerate(self.requests):
            if self.completed[i] or self.time<r['release_min']: continue
            if distances[i]==0:
                charge=self.waiting_cost*10; rewards[i]-=charge; self.total_cost+=charge; self.speed[i]=0
                continue
            self.departed[i]=True; self.speed[i]=self.speeds[actions[i]]
            remaining=sum(self.length[a] for a in r['route_arcs'][self.index[i]:])-self.offset[i]
            travel=min(distances[i],remaining)
            # Savings are restricted to the portion of the step that all
            # members traverse together before any member leaves this arc.
            key=(r['route_arcs'][self.index[i]],round(self.offset[i],5),float(self.speeds[actions[i]]))
            members=groups[key]; start=(members.index(i)//self.cap)*self.cap; members=members[start:start+self.cap]
            joint=min(travel,min(arc_remaining[j] for j in members))
            eta=0 if sizes[i]==1 else (0.1+0.3+max(0,sizes[i]-2)*0.5)/sizes[i]
            eta*=max(0,joint)/max(travel,1e-12)
            if sizes[i]>1: self.size_counts[int(sizes[i])]=self.size_counts.get(int(sizes[i]),0)+1
            tare=getattr(self,'tare_kg',np.full(self.n,45000.))[i]
            fuel,saving=self.travel_cost(travel,self.speed[i],tare+r['load_kg'],eta)
            rewards[i]-=fuel; self.total_cost+=fuel; self.saved+=saving
            self.offset[i]+=travel
            while self.index[i]<len(r['route_arcs']) and self.offset[i]>=self.length[r['route_arcs'][self.index[i]]]-1e-8:
                self.offset[i]-=self.length[r['route_arcs'][self.index[i]]]; self.index[i]+=1
            if self.index[i]==len(r['route_arcs']):
                arrival=self.time+travel/self.speed[i]*60
                self.completed[i]=True; self.completion_times[i]=arrival; penalty=max(0,arrival-r['deadline_min'])*.5
                self.total_cost+=penalty; rewards[i]+=200-penalty; self.late+=int(penalty>0)
        self.time+=10; done=self.time>=self.horizon or self.completed.all(); self.done=bool(done)
        if done: rewards[~self.completed]-=100; self.total_cost+=100*int((~self.completed).sum())
        return self.observation(),rewards,done,{'cost':self.total_cost,'saving':self.saved,'completed':int(self.completed.sum()),'late':self.late,'platoon_sizes':sizes.tolist()}

    def travel_cost(self,distance_km,speed_kmh,mass_kg,eta):
        """Legacy cost index, retained solely to reproduce diagnostic folders."""
        drag=.000030838*.0027778*1.6485*distance_km*1000*(speed_kmh/3.6)**2*getattr(self,'drag_multiplier',1.)
        fuel=.000030838*33*3600*distance_km/speed_kmh+drag*(1-eta)+getattr(self,'rolling_multiplier',1.)*.000030838*.0027778*.0981*mass_kg*distance_km
        return fuel,drag*eta

    def action_mask(self):
        mask=np.ones((self.n,len(self.speeds)),dtype=bool)
        for i,r in enumerate(self.requests):
            if self.completed[i] or self.time<r['release_min']: mask[i,1:]=False
            elif self.departed[i]: mask[i,0]=False
            if hasattr(self,'max_speed_kmh'):mask[i,self.speeds>self.max_speed_kmh[i]]=False
        return mask

    def graph_reference(self, mode='full', radius=None):
        radius=getattr(self,'radius',20) if radius is None else radius
        adj=np.zeros((self.n,self.n),dtype=np.float32); edge=np.zeros((self.n,self.n,9),dtype=np.float32)
        for i,a in enumerate(self.requests):
            if self.completed[i] or self.time<a['release_min']: continue
            ra=a['route_arcs'][self.index[i]:]
            for j,b in enumerate(self.requests):
                if i==j or self.completed[j] or self.time<b['release_min']: continue
                rb=b['route_arcs'][self.index[j]:]; common=set(ra)&set(rb)
                overlap=sum(self.length[k] for k in common)
                if overlap==0: continue
                terminal=not self.departed[i] and not self.departed[j] and a['origin']==b['origin']
                same_arc=self.departed[i] and self.departed[j] and ra[0]==rb[0]
                gap=abs(self.offset[i]-self.offset[j]) if same_arc else 0
                if not terminal and not (same_arc and gap<=radius): continue
                if mode=='distance' and not same_arc: continue
                catch=gap/40*60; feasible=terminal or catch<=overlap/100*60
                if mode=='full' and not feasible: continue
                adj[i,j]=1
                edge[i,j]=[float(terminal),float(same_arc),gap/350,abs(self.speed[i]-self.speed[j])/100,float(feasible),1/(1+abs(a['deadline_min']-b['deadline_min'])/60),overlap/1200,overlap/100/12,overlap/1200*.2]
                if mode=='stage': edge[i,j,2:]=0
        return adj,edge

    def graph(self, mode='full', radius=None):
        """Vectorized implementation of graph_reference for large fleets."""
        radius=getattr(self,'radius',20) if radius is None else radius
        ids=sorted(self.length); columns={a:k for k,a in enumerate(ids)}
        incidence=np.zeros((self.n,len(ids)),dtype=np.float64)
        arcs=np.full(self.n,-1); active=np.zeros(self.n,dtype=bool)
        origins=np.array([r['origin'] for r in self.requests]); deadlines=np.array([r['deadline_min'] for r in self.requests])
        for i,r in enumerate(self.requests):
            if self.completed[i] or self.time<r['release_min']:continue
            active[i]=True; remaining=r['route_arcs'][self.index[i]:]; arcs[i]=remaining[0]
            incidence[i,[columns[a] for a in remaining]]=1
        lengths=np.array([self.length[a] for a in ids])
        overlap=(incidence*lengths)@incidence.T
        terminal=(~self.departed[:,None])&(~self.departed[None,:])&(origins[:,None]==origins[None,:])
        same=self.departed[:,None]&self.departed[None,:]&(arcs[:,None]==arcs[None,:])
        gap=np.where(same,np.abs(self.offset[:,None]-self.offset[None,:]),0)
        feasible=terminal|(gap/40*60<=overlap/100*60)
        valid=active[:,None]&active[None,:]&(overlap>0)&(terminal|(same&(gap<=radius)))
        if mode=='distance':valid&=same
        if mode=='full':valid&=feasible
        np.fill_diagonal(valid,False)
        edge=np.stack([terminal,same,gap/350,np.abs(self.speed[:,None]-self.speed[None,:])/100,feasible,1/(1+np.abs(deadlines[:,None]-deadlines[None,:])/60),overlap/1200,overlap/1200,overlap/1200*.2],axis=-1).astype(np.float32)
        edge*=valid[:,:,None]
        if mode=='stage':edge[:,:,2:]=0
        return valid.astype(np.float32),edge

if __name__=='__main__':
    env=ArcSimulator(n=20,seed=0)
    done=False
    while not done: obs,reward,done,info=env.step(np.full(20,3))
    assert info['completed']==20
    print(info)
