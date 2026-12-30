"""Reproduce the four additional VIL training subsets for the frozen solver."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from hashlib import sha256
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'tasks/rain'))
from prepare import CATALOG, materialize, select
from audit_data import audit

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def plan(cache, original):
    pool = select(cache, 'full')['train']
    if len(pool) != 11906 or [x['id'] for x in pool[:192]] != [r['id'] for r in original['splits']['train'][::3]]:
        raise ValueError('Pilot differs from the head of the published event ordering')
    return {g: pool[i:i+192] for g, i in [('B',192), ('C',384)]}

def validate(records, excluded):
    if len(records) != 576 or len({r['id'] for r in records}) != 192:
        raise ValueError('Wrong training count')
    for field in ['id', 'event_sha256']:
        values = {r[field] for r in records}
        if len(values) != 192 or values.intersection(r[field] for r in excluded):
            raise ValueError('Overlapping data in ' + field)

def main():
    cli=ArgumentParser(description=__doc__)
    for key in ['cache','pilot','out']:
        cli.add_argument('--'+key, type=Path, required=True)
    args=cli.parse_args()
    manifest=args.pilot/'manifest.json'
    original=json.loads(manifest.read_text())
    if original['catalog_sha256']!=CATALOG or original['scale']!='pilot' or original['fold']!=0:
        raise ValueError('Use the SEVIR pilot, fold 0')
    groups=plan(args.cache, original)
    args.out.mkdir(parents=True,exist_ok=True)
    spec=dict(pilot=digest(manifest),rule='SHA-256 hlbench-sevir-1/select; A 0:192, B 192:384, C 384:576; nested first 64',
              event_groups={g:[r['id'] for r in rows]for g,rows in groups.items()})
    split_file=args.out/'refit-plan.json'
    if split_file.exists() and json.loads(split_file.read_text())!=spec:
        raise ValueError('Selection changed')
    split_file.write_text(json.dumps(spec,indent=2)+'\n')
    print('Frozen plan',digest(split_file),flush=True)
    excluded=sum(original['splits'].values(),[])
    for group,rows in groups.items():
        records=None
        for n in (192,64):
            name=f'rain-refit{group}{n}'
            root=args.out/name
            for d in ('input','target'):
                (root/'train'/d).mkdir(parents=True,exist_ok=True)
            new=materialize(root,'train',rows[:n],args.cache,
                            Namespace(workers=3,fold=0,scale='pilot',cache_only=False))
            if n==192:
                validate(new,excluded)
                records=new
                excluded.extend(new)
            elif new!=records[:3*n]:
                raise ValueError('Small split is not nested')
            for d in ('dev','test','private'):
                dest=root/d
                if not dest.exists():
                    shutil.copytree(args.pilot/d,dest)
                a,b=args.pilot/d,dest
                compare=lambda p:{f.relative_to(p):digest(f) for f in p.rglob('*') if f.is_file()}
                if compare(a)!=compare(b):
                    raise ValueError('Changed evaluation data')
            m={**original,'refit':dict(group=group,n=n,plan_sha256=digest(split_file)),
               'splits':{**original['splits'],'train':new}}
            (root/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
            report=audit(root)
            (args.out/(name+'.audit.json')).write_text(json.dumps(report,indent=2)+'\n')
            print(name,digest(root/'manifest.json'),report,flush=True)
if __name__=='__main__':
    main()
