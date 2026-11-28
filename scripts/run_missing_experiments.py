"""Run only the audited missing configurations without changing experiment code."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'src'))
import yaml
from hpo_project.runner import run, matrix

batch = ROOT / 'results/batches/missing_20261031'
batch.mkdir(parents=True, exist_ok=True)
lock = (batch / 'batch.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
expected_hash = json.loads((ROOT / 'report/data/snapshot_manifest.json').read_text())['source_hash']
def source_hash():
    return hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT / 'src/hpo_project').rglob('*.py')))).hexdigest()
assert source_hash() == expected_hash, 'Experiment source differs from audited cohort'
config = yaml.safe_load((ROOT / 'configs/experiments.yaml').read_text())
spaces = yaml.safe_load((ROOT / 'configs/search_spaces.yaml').read_text())
keys = ('dataset', 'condition', 'model', 'optimizer', 'budget', 'seed')
rows = list(csv.DictReader((ROOT / 'report/data/missing_planned_runs.csv').open()))
for row in rows:
    row['seed'] = int(row['seed'])
    row['budget'] = int(row['budget'])
planned = {tuple(x[k] for k in keys) for x in matrix(config)}
assert len(rows) == len({tuple(x[k] for k in keys) for x in rows})
assert all(tuple(x[k] for k in keys) in planned for x in rows)
(batch / 'plan.json').write_text(json.dumps({'source_hash': expected_hash, 'config': config, 'runs': rows}, indent=2))
state = {'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running', 'planned': len(rows), 'executed': 0, 'skipped': 0}
def save():
    temp = batch / 'status.tmp'
    temp.write_text(json.dumps(state, indent=2))
    temp.replace(batch / 'status.json')
save()
try:
    for n, item in enumerate(rows, 1):
        assert source_hash() == expected_hash, 'Source changed during batch; stopping'
        state['current'] = item
        state['position'] = n
        save()
        print(f'\nMissing batch {n}/{len(rows)}: {item}', flush=True)
        selected_config = dict(config, seeds=[item['seed']], optimizers=[item['optimizer']])
        if item['optimizer'] not in ('random', 'bayesian'):
            selected_config['budgets'] = [item['budget']]
        selection = {k: item[k] for k in ('dataset', 'condition', 'model', 'optimizer', 'seed')}
        counts = run(selected_config, spaces, selection, force=False, accept_legacy=False)
        assert counts['planned'] == 1
        state['executed'] += counts['run']
        state['skipped'] += counts['skip']
        save()
    state['status'] = 'complete'
except BaseException as error:
    state['status'] = 'stopped'
    state['error'] = repr(error)
    raise
finally:
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    save()
