"""Join the frozen 80-arm plan with independent CPU metrics; no imputation."""
import sys,json,math
from pathlib import Path
import numpy as np
package,out,qual=map(Path,sys.argv[1:4]);sys.path.insert(0,str(package/'source'))
from analysis import analyze
from metric_definitions import fixed_lag_margin
rows=json.loads((out/'query_geometry_identity.json').read_text());sync=json.loads((out/'sync/scores.json').read_text());lookup={(r['speaker'],r['query'],r['arm'],r['audio']):r for r in sync};assert len(lookup)==len(sync)
for r in rows:
    sp,q,label=r['speaker'],r['query'],'frozen' if r['arm']=='frozen' else 'lora'+str(r['seed']);x=[lookup.get((sp,q,label,a)) for a in ('aligned','source_minus8','source_plus8')]
    if all(a is not None for a in x):
        arrays=[np.load(out/'sync'/f'{sp}_{q}_{label}_{a}_distances.npz',allow_pickle=False)['distances'] for a in ('aligned','source_minus8','source_plus8')]
        r['sync_confidence']=x[0]['confidence'];r['sync_margin']=fixed_lag_margin(*arrays)
    else:r['sync_confidence']=None;r['sync_margin']=None
(out/'query_metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False));(out/'analysis.json').write_text(json.dumps(analyze(rows,json.loads((qual/'qualification.json').read_text())),indent=2,allow_nan=False))
