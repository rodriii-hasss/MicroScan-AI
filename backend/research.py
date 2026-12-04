"""Local append-only registry of experimental reports; no image payloads."""
import csv, hashlib, io, json, sqlite3
from contextlib import closing
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DB = BASE / 'research_data' / 'experiments.sqlite3'

def connect(db=DB):
    db=Path(db); db.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(db, timeout=15)
    con.row_factory=sqlite3.Row
    con.execute('''CREATE TABLE IF NOT EXISTS experiments (
        id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
        kind TEXT NOT NULL, source TEXT NOT NULL, sha256 TEXT NOT NULL,
        payload TEXT NOT NULL, UNIQUE(kind, sha256))''')
    con.commit(); return con

def record(kind, source, payload, db=DB):
    if kind not in ('training','autonomous_batch','autonomous_single') or not isinstance(payload,dict):
        raise ValueError('Tipo o informe inválido.')
    # Reject malformed reports before committing them to the registry.
    info=summary(kind,payload)
    if not isinstance(info['metrics'],dict) or not all(isinstance(v,dict) for v in info['metrics'].values()):
        raise ValueError('Métricas inválidas.')
    body=json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',',':'))
    digest=hashlib.sha256(body.encode()).hexdigest()
    with closing(connect(db)) as con, con:
        cur=con.execute('INSERT OR IGNORE INTO experiments(kind,source,sha256,payload) VALUES(?,?,?,?)',(kind,source,digest,body))
        row=con.execute('SELECT id FROM experiments WHERE kind=? AND sha256=?',(kind,digest)).fetchone()
        return row['id'],cur.rowcount==1

def sync(base=BASE, db=DB):
    base=Path(base); added=0; errors=[]
    paths=[(p,'training') for p in sorted((base/'models').glob('*.metrics.json'))]
    paths += [(p,'autonomous_batch') for p in sorted((base/'reports').glob('*.json'))]
    for path,kind in paths:
        try:
            data=json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(data,dict): raise ValueError('Informe no es un objeto JSON.')
            if kind=='training' and not all(k in data for k in ('split','history','test_macro_average')): raise ValueError('No es un informe de entrenamiento compatible.')
            if kind=='autonomous_batch' and not all(k in data for k in ('split','budget','seed','image_ids','summary')): continue
            _,new=record(kind,path.relative_to(base).as_posix(),data,db); added+=int(new)
        except (ValueError,OSError,TypeError,KeyError,IndexError) as exc: errors.append({'source':path.name,'error':str(exc)})
    return {'added':added,'errors':errors}

def record_scan(result,db=DB):
    payload={k:v for k,v in result.items() if k not in ('preview','entropy_map','acquired')}
    return record('autonomous_single','/api/autonomous/run',payload,db)[0]

def summary(kind,p):
    if kind=='training':
        splits=p['split']; return {'split':'test','samples':len(splits['test']),'epochs':len(p['history']),'input_size':p.get('input_size'),'seed':p.get('seed'),'metrics':p['test_macro_average']}
    if kind=='autonomous_batch': return {'split':p['split'],'samples':len(p['image_ids']),'budget':p['budget'],'seed':p['seed'],'metrics':p['summary']}
    return {'split':p['split'],'samples':1,'budget':p['budget'],'seed':p['seed'],'metrics':{k:{'foreground_fraction':v[-1]['foreground_fraction'],'area_fraction':v[-1]['area_fraction']} for k,v in p['strategies'].items()}}

def list_runs(db=DB):
    with closing(connect(db)) as con:
        rows=con.execute('SELECT id, recorded_at, kind, source, sha256, payload FROM experiments ORDER BY id DESC').fetchall()
    out=[]
    for r in rows:
        d=dict(r); p=json.loads(d.pop('payload')); d.update(summary(d['kind'],p)); out.append(d)
    return out

def detail(run_id,db=DB):
    with closing(connect(db)) as con: r=con.execute('SELECT * FROM experiments WHERE id=?',(run_id,)).fetchone()
    if r is None: raise KeyError('Experimento no encontrado.')
    d=dict(r);d['payload']=json.loads(d['payload']);return d

def export_csv(db=DB):
    f=io.StringIO(newline='');w=csv.writer(f);w.writerow(['id','recorded_at_utc','kind','source','sha256','split','samples','epochs','input_size','budget','seed','method','metric','value'])
    for r in list_runs(db):
        for method,metrics in r['metrics'].items():
            for metric,value in metrics.items():
                w.writerow([r.get(k,'') for k in ('id','recorded_at','kind','source','sha256','split','samples','epochs','input_size','budget','seed')]+[method,metric,value])
    return f.getvalue().encode('utf-8-sig')
