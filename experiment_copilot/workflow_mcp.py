"""Read-only, post-verification project memory. Keep separate from blind evaluation."""
from pathlib import Path
import json
import sqlite3
from fastmcp import FastMCP

ROOT=Path(__file__).resolve().parent
app=FastMCP('research-decisions')

@app.tool(annotations={'readOnlyHint':True})
def search_decisions(keyword:str)->list[dict]:
    """Retrieve verified historical decisions by job, model or report keyword."""
    query='"'+keyword.replace('"','""')+'"'
    db=sqlite3.connect((ROOT/'runs/workflow-memory.db').as_uri()+'?mode=ro',uri=True)
    rows=db.execute('SELECT job,model,body,run_id FROM evidence WHERE evidence MATCH ? ORDER BY rank LIMIT 5',(query,)).fetchall()
    db.close()
    return [dict(job=j,model=m,report=b,run_id=r) for j,m,b,r in rows]

@app.tool(annotations={'readOnlyHint':True})
def decision_evidence(job:str)->dict:
    """Return the source measurements and stopping decision from an accepted research job."""
    if not job.isascii() or not job.replace('-','').isalnum():
        raise ValueError(job)
    out=ROOT/'reports'/job
    receipt=json.loads((out/'accepted.json').read_bytes())
    plan=json.loads((out/'plan.json').read_bytes())
    assert plan['ticket']['id']==job and plan['decision']==receipt['decision']
    return dict(receipt=receipt,plan=plan)

if __name__=='__main__':
    app.run(show_banner=False)
