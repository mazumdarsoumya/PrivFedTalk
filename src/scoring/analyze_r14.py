"""R14 shard merge: geometry and identity rows joined with SyncNet scores and the paired fixed-lag margin. No contrasts here;
they are computed offline against the archived R8-B-SCORE rows for frozen MuseTalk and R7.13 lora42."""
import sys,json
from pathlib import Path
import numpy as np
pkg,out,N=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
sys.path.insert(0,str(pkg/'source'));from metric_definitions import fixed_lag_margin
rows=json.loads((out/'query_geometry_identity.json').read_text());sync=json.loads((out/'sync/scores.json').read_text())
sr={(x['speaker'],x['query'],x['arm'],x['audio']):x for x in sync}
dist=lambda k:np.load(out/'sync'/('_'.join(k)+'_distances.npz'),allow_pickle=False)['distances']
for r in rows:
    k=(r['speaker'],r['query'],r['arm']);keys=[(*k,a) for a in ('aligned','source_minus8','source_plus8')]
    if all(x in sr for x in keys):r.update(sync_confidence=sr[keys[0]]['confidence'],sync_offset=sr[keys[0]]['offset'],sync_margin=fixed_lag_margin(*(dist(x) for x in keys)))
    else:r.update(sync_confidence=None,sync_offset=None,sync_margin=None)
(out/'query_metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
(out/'analysis.json').write_text(json.dumps(dict(stage='R14-SCORE',rows=len(rows),window_frames=N),indent=2)+'\n');print('rows',len(rows))
