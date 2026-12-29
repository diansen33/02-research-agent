"""Catalog input identities, open only the selected window, and reconcile CPU receipts."""
from pathlib import Path
import json
import math
import tarfile
import re
from dispatch import REMOTE, command

ROOT=Path(__file__).resolve().parent

def catalog(spec):
    assert spec['mode']=='archive_only' and spec['replicas']==2 and spec['devices']==16
    assert spec['slots']==20 and spec['threshold']==.9 and spec['routing']=='least'
    files=sorted((ROOT/spec['archive']).glob('*/results*.tar.gz'))
    available={}
    for path in files:
        with tarfile.open(path) as t:
            for entry in t:
                name=entry.name.split('/')
                if name[-1]!='capacity.json' or not name[-2].startswith('M20-') or '-warm-' in name[-2]:
                    continue
                window=name[-2]
                rate=float(window.split('-')[-1])
                if rate not in spec['rates']:
                    continue
                if window in available:
                    raise ValueError(window)
                available[window]=dict(rate=rate,path=path.relative_to(ROOT/spec['archive']).as_posix(),
                                       member=entry.name.rsplit('/',1)[0])
    return available

def read_window(spec,item):
    path=ROOT/spec['archive']/item['path']
    with tarfile.open(path) as t:
        def data(name):
            return t.extractfile(item['member']+'/'+name)
        s=json.load(data('summary.json'))
        c=json.load(data('capacity.json'))
        rows=list(map(json.loads,data('requests.jsonl')))
        if '-steady-' in item['member']:
            assert json.load(data('admission.json'))['cap']==spec['slots']
    assert Path(s['model']).name==spec['model'] and s['routing']==spec['routing']
    assert s['rate']==item['rate'] and len(s['per_replica'])==spec['replicas']
    assert c['name']==item['member'].split('/')[-1] and s['requests']==len(rows)
    return s,c,rows

def packet(spec,item,job):
    s,c,rows=read_window(spec,item)
    fields='rid replica ok tokens ttft_ms tpot_ms end_s'.split()
    return dict(job=job,source=item,threshold=spec['threshold'],compiles=s['compiles'],
                queues=c['queue_quarter_medians'],rows=[{k:r[k] for k in fields} for r in rows])

def remote_review(client,payload):
    job=payload['job']
    assert re.fullmatch('[a-z0-9-]+',job)
    folder=f'{REMOTE}/runs/{job}'
    with client.open_sftp() as sftp:
        if job not in sftp.listdir(REMOTE+'/runs'):
            sftp.mkdir(folder)
            sftp.put(str(ROOT/'capacity_worker.py'),folder+'/capacity_worker.py')
            with sftp.open(folder+'/measurements.json','wx') as f:
                f.write(json.dumps(payload).encode())
            command(client,f'cd {folder} && python3 capacity_worker.py')
        with sftp.open(folder+'/measurements.json') as f:
            if json.load(f)!=payload:
                raise ValueError('Claim conflicts with the released measurements')
        with sftp.open(folder+'/receipt.json') as f:
            return json.load(f)

def verify(spec,item,receipt,job):
    s,c,rows=read_window(spec,item)
    assert receipt['source']==item and receipt['job']==job
    assert receipt['verdict']==c['verdict'] and receipt['compiles']==s['compiles']
    score=s['slo']['500']
    for key,value in dict(wall_s=s['wall_s'],attainment=score['attainment'],goodput=score['tokens_s'],
                          tokens_s=s['tokens_s'],ttft_p95_ms=s['ttft_ms']['p95'],
                          requests=400,passed=400*score['attainment']).items():
        if not math.isclose(receipt[key],value,rel_tol=1e-8):
            raise ValueError((job,key,value,receipt[key]))
    return [(r['id'],r['prompt_tokens']) for r in sorted(rows,key=lambda x:x['planned_s'])]
