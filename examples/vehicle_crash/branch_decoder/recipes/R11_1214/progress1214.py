"""Print a compact training snapshot without accessing any held-out test responses."""
import json,os,time,sys
from pathlib import Path
P=Path(__file__).resolve().parent
W=Path(os.getenv('WORK11','/dev/shm/R11_1214'))
def read(p):
    return p.read_text().strip() if p.is_file() else ''
def tail(p,n=1):
    if not p.exists():return []
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-(1<<16)))
        return f.read().decode('utf8','replace').splitlines()[-n:]
def J(p):
    try:return json.loads(read(p))
    except (ValueError,OSError):return {}
def rows(p):
    a=[]
    for line in read(p).splitlines():
        try:a.append(json.loads(line))
        except ValueError:pass
    return a
logs=P/'logs'
print(time.strftime('%F %T %Z'))
active=tail(logs/'run.log',4)
print(*active,sep='\n')
failed=[]
for f in logs.glob('*.status'):
    v=read(f)
    if v not in ('running','0',''):failed.append((f.stem,v))
for label,rc in failed:
    print('FAILED',label,rc)
    print(*[s[:180] for s in tail(logs/(label+'.log'),8)],sep='\n')
h=rows(W/'spatial/history.jsonl')
if h:
    d=h[-1]
    v=[(q['validation'],q['epoch']) for q in h if q.get('validation') is not None]
    print('spatial',d['epoch'],'of 120; loss',round(d['loss'],6),'best val score,epoch',min(v) if v else None)
if (W/'z').exists():print('encoded',len(list((W/'z').glob('*.pt'))))
t=rows(W/'trajectory/history.jsonl')
if t:
    q=t[-1]
    v=[(row['panel_rmse_mm']+.6*row['panel_relative_pct'],row['step']) for row in t if 'panel_rmse_mm' in row]
    print('dynamics',q['step'],'of 10000; loss',round(q['loss'],6),'best val score,step',min(v) if v else None)
r=W/'residual'
if (r/'cache').exists():print('rollouts',len(list((r/'cache').glob('*.ok'))))
for name in ('fullA','fullB','fullC'):
    d=rows(r/'runs'/name/'0.jsonl')
    if d:print(name,'rank0 stage,step',d[-1]['stage'],d[-1]['step'])
for name in ('select','fusion'):
    log=logs/(name+'.log')
    if log.exists():print(*tail(log,2),sep='\n')
for name in ('joint','geometry'):
    p=logs/(name+'.log')
    if p.exists():print(name,*(s[:175] for s in tail(p)),sep=' ')
if (P/'result.json').exists():print('published',read(P/'result.json')[:850])
