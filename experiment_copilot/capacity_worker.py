"""Independent CPU reviewer. Reads only the released measurements, never submits jobs."""
import json
import math
from pathlib import Path

def review(packet):
    rows=packet['rows']
    assert len(rows)==400 and len({r['rid'] for r in rows})==400
    assert {r['replica'] for r in rows}=={0,1}
    good=[r for r in rows if r['ok'] and r['ttft_ms']<=3000 and
          (r['tokens']==1 or r['tpot_ms'] is not None and r['tpot_ms']<=500)]
    wall=max(r['end_s'] for r in rows)
    ttft=sorted(r['ttft_ms'] for r in rows if r['ok'])
    attainment=len(good)/len(rows)
    queues=packet['queues']
    assert len(queues)==2
    contaminated=any(packet['compiles']) or any(None in q[1:] for q in queues)
    growing=any(None not in q[1:] and q[1]<q[2]<q[3] for q in queues)
    status='uncertain' if contaminated else ('pass' if attainment>=packet['threshold'] and not growing else 'fail')
    return dict(job=packet['job'],source=packet['source'],passed=len(good),requests=len(rows),
                attainment=attainment,wall_s=wall,goodput=sum(r['tokens'] for r in good)/wall,
                tokens_s=sum(r['tokens'] for r in rows if r['ok'])/wall,
                ttft_p95_ms=ttft[math.ceil(len(ttft)*.95)-1],verdict=status,
                compiles=packet['compiles'],queue_growth=growing)

if __name__=='__main__':
    receipt=review(json.loads(Path('measurements.json').read_bytes()))
    with Path('receipt.json').open('x') as f:
        json.dump(receipt,f,indent=2)
