"""Behavioral checks against the independent physical transition simulator."""
import copy, json, unittest
import numpy as np
from online_core import *
from incremental_rgcs import Problem, OnlinePolicy, REFERENCE

def closed_rollout(view, options):
    """No optimizer traces: execute profiles through physical transitions."""
    if not view.n: return 0.
    env=make_env(view.n,0,requests=view.requests,waiting_cost=view.waiting_cost)
    for name in ('index','offset','speed','departed','completed','tare_kg','max_speed_kmh'):
        setattr(env,name,getattr(view,name).copy())
    env.time=view.time;env.horizon=view.horizon
    start=env.time; reward=0.
    while not env.done:
        current=VisibleState(env)
        actions={gid:profile_action(current,k,options[gid],int(round((env.time-start)/10)))
                 for k,gid in enumerate(current.global_ids)}
        _,r,_,_=env.step(physical_action(env,actions));reward+=float(r.sum())
    return reward

def assert_score_match(problem, indices):
    options=[problem.options[k][j] for k,j in enumerate(indices)]
    predicted=problem.score(indices)
    actual=closed_rollout(problem.env,options)
    assert abs(predicted-actual)<1e-7,(predicted,actual,options)
    return abs(predicted-actual)

class OnlineTests(unittest.TestCase):
    def test_all_relation_modes(self):
        view=VisibleState(make_env(4,23,known_at_zero=4))
        for mode in ('distance','stage','full'):
            for cohort in (True,False):
                policy=OnlinePolicy(mode,budget=16,cohorts=cohort)
                actions=policy.action(view)
                self.assertEqual(len(actions),4)
                self.assertLessEqual(policy.total_queries,16)

    def test_full_support_and_feasibility(self):
        observed=set()
        for seed in range(100):
            env=make_env(40,seed)
            self.assertEqual(env.horizon,PUBLIC_HORIZON)
            self.assertTrue(all(r['release_min']==0 for i,r in enumerate(env.requests) if i%4==0))
            observed.update(r['release_min'] for r in env.requests if r['release_min']>0)
        self.assertEqual(observed,set(range(10,1441,10)))
        env=make_env(10,19)
        # Explicit last-tick release: constructive speed60 certificate.
        r=env.requests[-1];slack=r['deadline_min']-r['release_min']-r['route_km']
        r['release_min']=1440;r['deadline_min']=1440+r['route_km']+slack
        while not env.done:
            v=VisibleState(env)
            env.step(physical_action(env,{g:1 for g in v.global_ids}))
        self.assertTrue(env.completed.all());self.assertEqual(env.late,0)

    def test_time_zero_preserved(self):
        base=PhysicalArcSimulator(n=8,seed=12)
        new=make_env(8,12)
        for i in (0,4): self.assertEqual(base.requests[i],new.requests[i])

    def test_hidden_schedule_cannot_change_current_plan(self):
        env=make_env(8,7);v=VisibleState(env)
        self.assertEqual(len(v.requests),2)
        self.assertFalse(any(x is env for x in vars(v).values()))
        a=OnlinePolicy().action(v)
        for r in (r for r in env.requests if r['release_min']>0):
            r['release_min']=1440;r['route_arcs']=[-999];r['load_kg']=10**9
            r['deadline_min']=-999
        b=OnlinePolicy().action(VisibleState(env))
        self.assertEqual(a,b)
        self.assertEqual(v.requests,VisibleState(env).requests)

    def test_residual_pulses_and_no_retroactive_wait(self):
        o=(1,2,3,2)
        self.assertEqual(residual(o,1),(1,1,3,2))
        self.assertEqual(residual(o,3),(1,0,2,2))
        self.assertEqual(residual(o,6),(1,0,0,1))
        self.assertEqual(residual(o,9),(1,0,0,0))
        env=make_env(4,5);env.step(physical_action(env,{0:1}))
        view=VisibleState(env);p=Problem(view,warm={0:((1,3,0,0),0)})
        self.assertIn(0,p.repairs)
        self.assertTrue(all(p.options[0][j][1]==0 for j in range(len(p.options[0]))))

    def test_scoring_all_profile_types_cap_chunks_and_horizon(self):
        env=make_env(7,3,known_at_zero=7)
        # Seven coincident vehicles exercise 3+3+1 capacity chunks.
        template=copy.deepcopy(env.requests[0])
        for i in range(7):env.requests[i]=dict(copy.deepcopy(template),id=i)
        for wait in (0.,.03):
            env.waiting_cost=wait
            p=Problem(VisibleState(env))
            for option in ((1,0,0,0),(1,3,0,0),(1,0,4,3),(4,0,0,0),(5,0,0,0),(5,3,0,0)):
                indices=[p.options[k].index(option) for k in range(7)]
                assert_score_match(p,indices)
            rng=np.random.default_rng(30)
            for _ in range(10):
                assert_score_match(p,[int(rng.integers(len(opts))) for opts in p.options])
        env.step(physical_action(env,{i:1 if i%2 else 3 for i in range(7)}))
        p=Problem(VisibleState(env))
        assert_score_match(p,p.solo())
        v=VisibleState(env);v.horizon=v.time+10
        p=Problem(v);assert_score_match(p,p.incumbent)

    def test_batch_reveal_removal_and_replanning(self):
        env=make_env(4,10)
        for r in env.requests[1:]:
            slack=r['deadline_min']-r['release_min']-r['route_km']
            r['release_min']=10;r['deadline_min']=10+r['route_km']+slack
        policy=OnlinePolicy(budget=24)
        policy.action(VisibleState(env))
        env.step(physical_action(env,{0:1}))
        policy.action(VisibleState(env))
        self.assertEqual(policy.logs[-1]['new_ids'],[1,2,3])
        env.step(physical_action(env,{g:1 for g in VisibleState(env).global_ids}))
        policy.action(VisibleState(env))
        self.assertEqual(policy.logs[-1]['new_ids'],[])
        self.assertEqual(len(policy.logs),3)
        env.completed[0]=True
        policy.action(VisibleState(env))
        self.assertNotIn(0,policy.plan)
        for log in policy.logs:
            self.assertLessEqual(log['full_queries'],24)
            self.assertGreaterEqual(log['chosen_score']+1e-8,log['incumbent_score'])

    def test_episode_budget_and_forecast(self):
        env=make_env(8,5,known_at_zero=8)
        policy=OnlinePolicy(budget=24,episode_budget=25)
        for _ in range(3):
            actions=policy.action(VisibleState(env))
            if policy.logs[-1]['chosen_score'] is not None:
                p=policy.last_problem
                indices=[p.options[k].index(policy.plan[g][0]) for k,g in enumerate(p.env.global_ids)]
                assert_score_match(p,indices)
            env.step(physical_action(env,actions))
        self.assertLessEqual(policy.total_queries,25)
        self.assertEqual(policy.logs[-1]['full_queries'],0)

if __name__=='__main__':
    unittest.main(verbosity=2)
