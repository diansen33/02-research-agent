"""Regrade archived responses without importing the inference or optimizer runtime."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from fault_rubric import score, EQUIVALENTS

def regrade(folder):
    def read(name):
        return json.loads((folder/name).read_bytes())
    def rows(name):
        return map(json.loads,(folder/name).read_bytes().splitlines())
    cases=read('cases.json')
    fixes=read('resolutions.json')
    saved=read('recovery-report.json')
    test={k for k,v in cases.items() if v['split']=='val'}
    grades=defaultdict(dict)
    recs=defaultdict(dict)
    for r in rows('investigations.jsonl'):
        arm,k=r['arm'],r['case']
        if arm=='dev':
            continue
        calls=r['trace']
        a=calls[-1]['arguments']
        reads=(calls[0]['arguments']['logs'] if arm=='batch' else
               [calls[0]['arguments']['log']]+calls[1]['arguments']['logs'])
        assert a==r['submission'] and reads==r['reads'] and k not in grades[arm]
        checks=score(k,cases[k],reads,a)
        new=int(all(checks.values()))
        grades[arm][k]=dict(old=r['score'],new=new,**checks)
    for r in rows('recommendations.jsonl'):
        arm,k=r['arm'],r['case']
        assert k not in recs[arm] and r['score']==int(r['chosen']==fixes[k]['action'])
        recs[arm][k]=r['score']
    assert set(grades)=={'batch','adaptive','retrieval'} and set(recs)=={'batch','retrieval'}
    results={}
    for arm,items in grades.items():
        assert set(items)==test
        totals={x:sum(row[x] for row in items.values()) for x in next(iter(items.values()))}
        assert totals['old']==saved['diagnosis']['arms'][arm]['all']['passed']
        totals['changed']=[k for k,v in items.items() if v['old']!=v['new']]
        totals['by_project']={p:sum(v['new'] for k,v in items.items() if cases[k]['project']==p)
                              for p in ('Agent','MoE','Router')}
        results[arm]=totals
    assert all(set(r)==set(fixes) for r in recs.values())
    assert saved['seed_retained']
    summary=dict(diagnosis=results,total=len(test),recommendation={k:sum(r.values()) for k,r in recs.items()},
                 recommendation_total=len(fixes),seed_retained=True,
                 reasons={k:list(v.values()) for k,v in EQUIVALENTS.items()},details=grades)
    dest=folder.with_name(folder.name+'-rescore-v2')
    dest.mkdir(exist_ok=True)
    (dest/'scores.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(results,summary['recommendation'])

if __name__=='__main__':
    regrade(Path(sys.argv[1]))
