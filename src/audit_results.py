"""Independent saved-file replay, event contract audit, provenance and report."""
import argparse, csv, hashlib, json, os, statistics
from collections import defaultdict
from online_core import *
from incremental_rgcs import Problem, REFERENCE
from run_pilot import replay, dump

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def inventory():
    found={}
    for base in (ROOT.parent/'GNN_CTDE_KBS',ROOT.parent/'Draft2_v4'):
        for directory,dirs,files in os.walk(base):
            dirs[:]=[d for d in dirs if d not in ('__pycache__','.git')]
            for name in files:
                p=Path(directory)/name;s=p.stat()
                found[str(p.relative_to(ROOT.parent))]=[s.st_size,s.st_mtime_ns]
    return found

def audit(out):
    specs={x['name']:x for x in json.loads((out/'instances.json').read_text(encoding='utf-8'))}
    rows=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    checks=dict(replayed_episodes=0,event_contracts=0,score_rechecks=0,
                zero_query_events=0,replans_without_arrival=0,events_before_last_release=0,
                group_events=0,accepted_improvements=0,max_score_error=0.)
    for row in rows:
        spec=specs[row['case']];folder=out/row['case']/row['method']
        actions=json.loads((folder/'actions_and_states.json').read_text(encoding='utf-8'))
        actual=replay(spec['requests'],spec['seed'],spec['waiting_cost'],actions)
        for key in ('J','fuel_liters','completed','late','waiting_vehicle_minutes'):
            assert abs(actual[key]-row[key])<1e-8
        assert row['completed']==row['n'] and row['late']==0
        checks['replayed_episodes']+=1
        events=json.loads((folder/'events_and_profiles.json').read_text(encoding='utf-8'))
        event_by_time={e['time']:e for e in events}
        assert len(event_by_time)==len(events)
        for e in events:
            assert 0<=e['full_queries']<=protocol['event_budget']
            scores=e['accepted_scores']
            assert scores[0]==e['incumbent_score'] and scores[-1]==e['chosen_score']
            assert all(b>a+1e-9 for a,b in zip(scores,scores[1:]))
            assert e['chosen_score']>=e['incumbent_score']-1e-8
            assert set(map(int,e['chosen_options']))==set(e['active_ids'])
            assert all(r['release_min']<=e['time'] for r in e['snapshot']['requests'])
            checks['event_contracts']+=1
            checks['replans_without_arrival']+=not bool(e['new_ids'])
            checks['events_before_last_release']+=e['time']<max(r['release_min'] for r in spec['requests'])
            checks['group_events']+=bool(e['groups'])
            checks['accepted_improvements']+=len(scores)-1
        # Reconstruct representative extended incumbents from prior saved plans
        # and actual physical state, rather than trusting saved forecast numbers.
        if events:
            env=make_env(spec['n'],spec['seed'],requests=spec['requests'],waiting_cost=spec['waiting_cost'])
            warm={}
            for action_row in actions:
                view=VisibleState(env);e=event_by_time.get(env.time)
                assert (e is not None)==bool(view.n), 'Must replan every nonempty tick'
                if e:
                    assert view.global_ids==tuple(e['active_ids'])
                    assert view.record()==e['snapshot']
                    for k,g in enumerate(view.global_ids):
                        assert profile_action(view,k,e['chosen_options'][str(g)])==action_row['actions'][g]
                    if e['new_ids'] or int(env.time)%200==0:
                        mode=row['method'].removeprefix('online_')
                        p=Problem(view,'full' if mode=='no_cohort' else mode,warm)
                        initial=p.score(p.incumbent)
                        selected=[p.add_option(k,e['chosen_options'][str(g)]) for k,g in enumerate(view.global_ids)]
                        chosen=p.score(selected)
                        error=max(abs(initial-e['incumbent_score']),abs(chosen-e['chosen_score']))
                        assert error<1e-7
                        checks['max_score_error']=max(checks['max_score_error'],error)
                        checks['score_rechecks']+=2
                    warm={g:(tuple(e['chosen_options'][str(g)]),env.time) for g in view.global_ids}
                else: warm={}
                env.step(action_row['actions'])
    # The speed60 paired runs are constructive joint feasibility certificates.
    cert=[]
    for name,spec in specs.items():
        speed60=next(r for r in rows if r['case']==name and r['method']=='speed60')
        assert speed60['completed']==spec['n'] and speed60['late']==0
        for r in spec['requests']:
            earliest=r['release_min']+r['route_km']
            assert earliest<=r['deadline_min']<=PUBLIC_HORIZON
            cert.append(dict(case=name,request_id=r['id'],release=r['release_min'],
                 earliest_solo60_arrival=earliest,deadline=r['deadline_min'],
                 slack_min=r['deadline_min']-earliest,service_horizon=PUBLIC_HORIZON))
    dump(out/'feasibility_certificates.json',cert)
    old=json.loads((ROOT/'old_files_inventory.json').read_text(encoding='utf-8'))
    now=inventory()
    assert old==now, 'Historical file size/mtime inventory changed'
    hashes=json.loads((ROOT/'old_files_sha256.json').read_text(encoding='utf-8'))
    for name,digest in hashes.items(): assert sha(ROOT.parent/name)==digest,name
    vendor=json.loads((ROOT/'source_provenance.json').read_text(encoding='utf-8'))['vendor_sha256']
    for name,digest in vendor.items():assert sha(ROOT/'vendor'/name)==digest,name
    checks.update(old_inventory_files_unchanged=len(old),old_content_hashes_unchanged=len(hashes),
                  vendor_hashes_unchanged=len(vendor),joint_feasibility_cases=len(specs),
                  individually_feasible_requests=len(cert))
    dump(out/'independent_audit.json',checks)
    dump(out/'runtime.json',dict(python=sys.version,numpy=np.__version__,platform=sys.platform))
    source_files=list((ROOT/'code').glob('*.py'))+list((ROOT/'vendor').rglob('*.py'))
    dump(out/'source_sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in source_files})
    report(rows,checks,out)
    print(json.dumps(checks,indent=2),flush=True)

def report(rows,checks,out):
    by=defaultdict(dict)
    for r in rows:by[r['case']][r['method']]=r
    lines=['# 增量式 RGCS 小规模验证（2026-10-19）','',
      '本次仅修改独立新版本，未改论文。旧版批量实验不能当作在线结果使用。','',
      '## 问题设置','',
      '- 最大 platoon size = 3；10 分钟更新一次，只有当前动作提交执行。',
      '- 原始实例中 time 0 已知的请求（ID % 4 == 0）及其所有属性保持原样。',
      '- 其余请求释放时间独立均匀采样于 {10,20,...,1440} 分钟，允许同时释放。',
      '- 释放截止为 1440，服务截止为 2580 分钟；后者由公开路网最大最短路 958 km 与最大 slack 180 分钟确定，不读取隐藏请求。',
      '- 新释放请求 deadline = release + ceil(route_km) + 原始正 slack。60 km/h 单车行驶能按时完成；全部实例另用 speed60 同时执行作联合可行性证据。',
      '- 4 个均匀随机实例：4/8 辆 × 2 个固定种子。另有 2 个确定性边界压力实例（1430/1440 分钟释放、同时到达、等待成本 0/0.03），不混入随机分布的统计解释。','',
      '## 实现与预算','',
      '规划器接收断开的 active-only 快照，不含未释放请求对象或完整环境引用。每个非空决策点重建 profiles、关系和当前/未来轨迹候选组。旧计划按已经执行的 tick 裁剪；新请求以准确的 cost-aware 参考规则接入，联合重新评分。已出发车辆不得重新等待，已完成车辆退出搜索。', '',
      '每个决策点最多 48 次完整目标查询（包括初始 incumbent），全 episode 预算未设上限。surrogate 单独计数，不计作完整查询；没有新请求时仍重规划。无候选组控制使用相同 profiles、incumbent 和每事件查询上限，将候选组预算用于单车/双车搜索。各方法实际 episode 总查询数和耗时见 summary.csv，不能把每事件等预算解读成跨 episode 等计算量。','',
      '非劣保证只针对“该决策点、当前已知活跃请求、扩展后的 incumbent”的剩余目标；没有声称在线整个 episode 相对参考规则必然更好。deadline 在原物理模型中仍按迟到成本处理；这里通过生成规则及 speed60 证明实例存在全体按时完成的方案，不声称任意策略必然按时完成。','',
      '## 配对结果','',
      '| 实例 | 规则 J | distance J | stage J | full J | 无候选组 J |',
      '|---|---:|---:|---:|---:|---:|']
    for name,methods in by.items():
        vals=[methods[m]['J'] for m in ('cost_aware_batch','online_distance','online_stage','online_full','online_no_cohort')]
        lines.append('| '+name+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
    equal=sum(abs(m['online_stage']['J']-m['online_full']['J'])<1e-8 for m in by.values())
    stage_wins=sum(m['online_stage']['J']>m['online_distance']['J']+1e-8 for m in by.values())
    group_wins=sum(m['online_stage']['J']>m['online_no_cohort']['J']+1e-8 for m in by.values())
    lines+=['',f'全部 {len(rows)} 次运行完成率 100%，迟到 0；每次保存并重新回放动作。stage/full 在 {equal}/{len(by)} 个实例中 J 相同，stage 相对 distance 改善 {stage_wins} 个实例，相对无候选组改善 {group_wins} 个实例。', '',
       '## 如何解释这些结果','',
       '这是机制正确性和可运行性验证，只有 4 个随机实例，且 4/8 辆在 1440 分钟内较稀疏。结果不足以证明 stage/full 普遍等价，也不足以据此删除 future trace groups、outsider potential 或其他未独立消融的设计。建议保持新实现中的这些设计，扩大请求密度、规模和种子后再确定论文中的简化范围。','',
       '当前新增在线机制已与旧稿的一次性、全部揭示后规划不同；将来写入论文时应按新语义修改问题定义、算法流程和保证范围。此次遵照用户范围保留旧稿。','',
       '## 验证证据','',
       f'- 独立磁盘动作回放：{checks["replayed_episodes"]} 次；事件合同核验：{checks["event_contracts"]} 次。',
       f'- 从真实物理状态重算已选方案/扩展 incumbent：{checks["score_rechecks"]} 次，最大差值 {checks["max_score_error"]:.3g}。',
       f'- 无新请求仍重规划 {checks["replans_without_arrival"]} 次；末次释放前就进行联合搜索 {checks["events_before_last_release"]} 次。',
       f'- 历史文件大小/mtime 清单 {checks["old_inventory_files_unchanged"]} 项一致；原始源码、最新 cap3 实验与稿件的内容哈希 {checks["old_content_hashes_unchanged"]} 项一致。',
       '- verify_online.py 另验证全时间网格覆盖、time 0 保持、隐藏请求隔离、加速脉冲裁剪、同步释放、已完成退出、无到达 tick、事件/episode 预算、3+3+1 容量分组、适应性 profiles 和截断 horizon 下评分一致性。','',
       '数据：summary.csv；逐事件 profiles/快照：各实例/各方法/events_and_profiles.json；逐步状态与动作：actions_and_states.json；可行性：feasibility_certificates.json；独立核验：independent_audit.json。','',
       '开发过程中的 pilot_b48 和 pilot_b48_verified 是失败后保留的部分输出（JSON 序列化、full surrogate 继承调用已修复）；正式可用结果仅 pilot_b48_final。']
    (out/'REPORT_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='pilot_b48_final')
    audit(ROOT/'results'/p.parse_args().name)
