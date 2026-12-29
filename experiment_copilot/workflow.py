"""Budgeted MoE research handoff. Only archival CPU review is authorized."""
import argparse
import csv
import getpass
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import TypedDict

import optuna
from optuna.distributions import CategoricalDistribution
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt,Command
from capacity_archive import ROOT,catalog,read_window,packet,remote_review,verify

os.environ['MLFLOW_DISABLE_TELEMETRY']='true'
os.environ['MLFLOW_DISABLE_AGENT_HINT']='1'
import mlflow

class State(TypedDict,total=False):
    spec:dict
    windows:dict
    prior:list
    receipts:list
    action:dict
    reason:str
    incoming:dict
    remaining:float

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def location(spec):
    return ROOT/'reports'/spec['id']

def trace(spec,event,**kw):
    with (location(spec)/'trace.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(dict(event=event,**kw),ensure_ascii=False),file=f)

def inventory(state):
    spec=state['spec']
    windows=catalog(spec)
    prior=[]
    for n,w in windows.items():
        if '-steady-' in n:
            continue
        summary,cap,_=read_window(spec,w)
        assert summary['requests']==80
        prior.append(dict(name=n,rate=w['rate'],verdict=cap['verdict'],**summary['slo']['500']))
    remaining=min(spec['wall_budget_s'],3600*spec['gpu_hours']/spec['devices'])
    remaining-=spec['startup_reserve_s']+spec['cleanup_reserve_s']
    trace(spec,'inventory',short=prior,remaining_s=remaining)
    return dict(windows=windows,prior=prior,remaining=remaining,receipts=[])

def choose(state):
    spec=state['spec']
    rates=spec['rates']
    # Maximize confirmed rate. Never pool 80-request scores with 400-request tests.
    distribution=CategoricalDistribution(rates)
    study=optuna.create_study(direction='maximize')
    for rate in rates:
        short=[x for x in state['prior'] if x['rate']==rate and x['verdict']!='uncertain']
        if len(short)>=2 and all(r['verdict']=='pass' for r in short):
            study.add_trial(optuna.trial.create_trial(params={'rate':rate},distributions={'rate':distribution},value=rate))
    history=state['receipts']
    upper=study.best_params['rate'] if study.trials else max(rates)
    reason='授权范围内的候选窗口已用尽'
    for rate in sorted((v for v in rates if v<=upper),reverse=True):
        rows=[r for r in history if r['source']['rate']==rate]
        if rows and rows[-1]['verdict']=='pass':
            reason=f'{rate:.3f} 通过稳态门禁，停止下探'
            break
        if rows and rows[-1]['verdict']=='fail':
            continue
        if len(rows)>=spec['limit_per_rate']:
            continue
        candidates=sorted((w for n,w in state['windows'].items() if '-steady-' in n and w['rate']==rate),
                          key=lambda w:('clean' in w['member'],w['member']))
        if len(rows)>=len(candidates):
            reason='没有可用的独立归档，停止并报告证据缺口'
            break
        if state['remaining']<spec['window_reserve_s']:
            reason='剩余模拟预算不足以覆盖下个窗口'
            break
        item=candidates[len(rows)]
        why=('首窗证据不确定，读取同配置独立归档' if rows else
             '短窗最高通过点需要长窗验证' if not history else '更高速率未获稳态支持，下探相邻速率')
        action=dict(job=f"{spec['id']}-{len(history)+1:02}",source=item,why=why,
                    remaining_s=state['remaining'],operation='review_archive_only')
        save(location(spec)/'plan.json',dict(ticket=spec,completed=history,pending=action))
        trace(spec,'propose',**action)
        return dict(action=action)
    return dict(action={},reason=reason)

def claim(state):
    return dict(incoming=interrupt(state['action']))

def accept(state):
    spec=state['spec']
    action=state['action']
    r=state['incoming']
    ids=verify(spec,action['source'],r,action['job'])
    if state['receipts']:
        first=state['receipts'][0]
        prior=verify(spec,first['source'],first,first['job'])
        if prior!=ids:
            raise ValueError('Different prompt identities, order or lengths')
    assert r['wall_s']<=state['remaining']
    trace(spec,'verified',**r)
    return dict(receipts=state['receipts']+[r],remaining=state['remaining']-r['wall_s'])

def decisions(rows):
    feasible=[r for r in rows if r['verdict']=='pass']
    if feasible:
        return f"已验证最高速率 {max(r['source']['rate'] for r in feasible):.3f} req/s"
    return '尚无稳态通过点，暂不发布容量'

def publish(state):
    spec=state['spec']
    out=location(spec)
    rows=state['receipts']
    conclusion=decisions(rows)
    assert len({r['job'] for r in rows})==len(rows)
    fields=['job','archive','member','rate','passed','requests','attainment','goodput','tokens_s','ttft_p95_ms','wall_s','verdict','compiles']
    with (out/'evidence.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r,archive=r['source']['path'],**r['source']))
    lines=['# '+spec['goal'],'',f"**{conclusion}。** {state['reason']}。",'',
           '按历史归档做决策回测，每个窗口的通过率要求至少 90%。首包不超过 3 秒，逐 token 延迟不超过 500 ms，单 token 免验后者。计分期间出现编译或队列采样不完整时判为不确定。','',
           '| 到达率 req/s | 达标请求 | 达标 tok/s | 总 tok/s | 首包 P95 ms | 含排空秒数 | 判定 |',
           '|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['source']['rate']:.3f} | {r['passed']}/{r['requests']} | {r['goodput']:.2f} | {r['tokens_s']:.2f} | {r['ttft_p95_ms']:.0f} | {r['wall_s']:.1f} | {r['verdict']} |")
    cost=sum(r['wall_s'] for r in rows)
    lines.extend(['',f"历史计分窗合计 {cost:.1f} 秒，折合 {cost*spec['devices']/3600:.2f} 卡时。扣除启动和清理预留后，模拟余量 {state['remaining']:.1f} 秒。本次实际新增 GPU 卡时为 0。",'',
                  '归档反馈仅支持相同模型、路由、每副本槽数和输入的结论。未覆盖的速率保持未知。'])
    if rows and not any(r['verdict']=='pass' for r in rows):
        lines.extend(['','下一步先定位计分期编译，确认预热覆盖。现有短窗不得代替稳态结果，不自动追加 GPU 任务。'])
    trace(spec,'close',decision=conclusion,remaining_s=state['remaining'])
    save(out/'plan.json',dict(ticket=spec,prior=state['prior'],completed=rows,pending=None,
                              decision=conclusion,remaining_s=state['remaining'],stop=state['reason']))
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    mlflow.set_tracking_uri('sqlite:///'+(ROOT/'runs/workflow-mlflow.db').as_posix())
    client=mlflow.MlflowClient()
    name='Experiment-Copilot-Archive'
    exp=client.get_experiment_by_name(name)
    eid=exp.experiment_id if exp else client.create_experiment(name,artifact_location=(ROOT/'runs/artifacts').as_uri())
    with mlflow.start_run(experiment_id=eid,run_name=spec['id']) as active:
        mlflow.log_params({k:spec[k] for k in ('mode','devices','slots','routing','wall_budget_s','gpu_hours')})
        for i,r in enumerate(rows):
            mlflow.log_metrics({k:r[k] for k in ('attainment','goodput','tokens_s','ttft_p95_ms','wall_s')},step=i)
        mlflow.log_metrics(dict(verified_windows=len(rows),historical_seconds=cost,new_gpu_hours=0))
        for name in ['trace.jsonl','report.md','plan.json','evidence.csv']:
            mlflow.log_artifact(str(out/name))
        run_id=active.info.run_id
    with sqlite3.connect(ROOT/'runs/workflow-memory.db') as db:
        db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS evidence USING fts5(job,model,body,run_id UNINDEXED)')
        db.execute('DELETE FROM evidence WHERE job=?',(spec['id'],))
        db.execute('INSERT INTO evidence VALUES (?,?,?,?)',(spec['id'],spec['model'],'\n'.join(lines),run_id))
    save(out/'accepted.json',dict(run_id=run_id,verified=len(rows),decision=conclusion,gpu_hours=0))
    return dict(reason=conclusion)

def graph(db):
    g=StateGraph(State)
    for fn in (inventory,choose,claim,accept,publish):
        g.add_node(fn.__name__,fn)
    g.add_edge(START,'inventory')
    g.add_edge('inventory','choose')
    g.add_conditional_edges('choose',lambda s:'claim' if s['action'] else 'publish')
    g.add_edge('claim','accept')
    g.add_edge('accept','choose')
    g.add_edge('publish',END)
    return g.compile(checkpointer=SqliteSaver(db))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('ticket',type=Path)
    parser.add_argument('role',choices=['plan','local','ssh'])
    parser.add_argument('--host')
    parser.add_argument('--port',type=int)
    parser.add_argument('--user')
    args=parser.parse_args()
    spec=json.loads(args.ticket.read_bytes())
    assert re.fullmatch('[a-z0-9-]{2,60}',spec['id'])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out=location(spec)
    if args.role=='plan':
        out.mkdir()
    config={'configurable':{'thread_id':spec['id']},'recursion_limit':100}
    with sqlite3.connect(out/'state.db',check_same_thread=False) as db:
        app=graph(db)
        if args.role=='plan':
            app.invoke({'spec':spec},config)
            print(app.get_state(config).values['action'])
            return
        s=app.get_state(config)
        if s.values['spec']!=spec:
            raise ValueError('Ticket changed after planning')
        if not s.next:
            print(s.values['reason'])
            return
        from contextlib import ExitStack
        with ExitStack() as stack:
            if args.role=='ssh':
                import paramiko
                client=stack.enter_context(paramiko.SSHClient())
                client.load_system_host_keys()
                client.connect(args.host,port=args.port,username=args.user,password=getpass.getpass())
            else:
                from capacity_worker import review
            while s.next:
                if not s.interrupts:
                    raise RuntimeError(s.next)
                action=s.interrupts[0].value
                data=packet(spec,action['source'],action['job'])
                receipt=remote_review(client,data) if args.role=='ssh' else review(data)
                trace(spec,'claim',job=action['job'],host=args.role)
                app.invoke(Command(resume=receipt),config)
                s=app.get_state(config)
            print(s.values['reason'])

if __name__=='__main__':
    main()
