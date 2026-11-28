"""Inventory selected-fit warnings; optionally retry two fixed configurations at higher iteration caps.
These diagnostic refits do not repeat search or replace primary experiment results.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)
OUT = ROOT / 'results/diagnostics/convergence'
OUT.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument('--retry-examples', action='store_true')
parser.add_argument('--only-dataset', choices=['superconductivity','credit_default'])
parser.add_argument('--classification-max-iter', type=int, default=50000)
args = parser.parse_args()
manifest = json.loads((ROOT / 'report/data/snapshot_manifest.json').read_text())
rows = []
cases = {}
for name in manifest['files']:
    result = json.loads((ROOT / 'results/runs' / name).read_text())
    config = result['config']
    for summary in result['summaries']:
        if summary['best_trial_converged'] and summary['refit_converged']:
            continue
        eligible = ([t for t in result['trials'] if t['resource'] == 1]
                    if config['optimizer'] == 'halving' else result['trials'][:summary['budget']])
        selected = max(eligible, key=lambda t: t['score'])
        assert selected['params'] == summary['best_params']
        case_key = json.dumps({k: config[k] for k in ['dataset','condition','model','seed']}, sort_keys=True) + json.dumps(selected['params'], sort_keys=True)
        case_id = hashlib.sha256(case_key.encode()).hexdigest()[:16]
        row = dict(file=name, case_id=case_id,
                   **{k: config[k] for k in ['dataset','condition','model','optimizer','seed']},
                   budget=summary['budget'], selected_trial_warning=not summary['best_trial_converged'],
                   refit_warning=not summary['refit_converged'], validation_score=summary['validation_score'],
                   best_params=json.dumps(summary['best_params'],sort_keys=True),
                   selected_messages=json.dumps(selected.get('convergence_warnings',[])),
                   refit_messages=json.dumps(summary.get('refit_convergence_warnings',[])))
        rows.append(row)
        cases.setdefault(case_id, dict(config=config, summary=summary, sources=[]))['sources'].append(name)
with (OUT / 'flagged_summaries.csv').open('w') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
by_dataset = {}
for row in rows:
    count = by_dataset.setdefault(row['dataset'],dict(summaries=0,selected_warnings=0,refit_warnings=0))
    count['summaries'] += 1
    count['selected_warnings'] += row['selected_trial_warning']
    count['refit_warnings'] += row['refit_warning']
summary = dict(source_hash=manifest['source_hash'], flagged_summaries=len(rows),
               unique_runs=len({r['file'] for r in rows}), unique_selected_configurations=len(cases), by_dataset=by_dataset)
(OUT/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
if not args.retry_examples:
    sys.exit(0)

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import get_scorer
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from hpo_project.datasets import load_dataset, prepare_split
from hpo_project.models import make_model
from hpo_project.convergence import fit_with_diagnostics

def evaluate_fold(estimator, X, y, train, valid, scoring):
    with threadpool_limits(limits=1):
        fitted, messages = fit_with_diagnostics(clone(estimator), X.iloc[train], y.iloc[train])
        value = get_scorer(scoring)(fitted, X.iloc[valid], y.iloc[valid])
    return dict(score=float(value), warnings=messages, iterations=np.asarray(fitted['model'].n_iter_).tolist())

choices = []
for dataset,condition,optimizer,budget,seed in [('superconductivity','base','grid',100,1),('credit_default','small','grid',100,5)]:
    match = next(r for r in rows if all(r[k] == v for k,v in zip(['dataset','condition','optimizer','budget','seed'],[dataset,condition,optimizer,budget,seed])))
    choices.append((match['case_id'],cases[match['case_id']]))
for case_id,case in choices:
    config=case['config']; task=config['dataset_spec']['task']; is_regression=task=='regression'
    if args.only_dataset and config['dataset'] != args.only_dataset:
        continue
    cap=200000 if is_regression else args.classification_max_iter
    print(f'Retry {case_id}: {config["dataset"]}, {config["condition"]}, seed {config["seed"]}; max_iter={cap}',flush=True)
    tick=time.perf_counter()
    X,y=load_dataset(config['dataset'],config['dataset_spec'],config['seed'])
    Xtr,_,ytr,_=prepare_split(X,y,task,config['condition'],config['seed'])
    cv=(KFold if is_regression else StratifiedKFold)(n_splits=config['cv_folds'],shuffle=True,random_state=config['seed'])
    estimator=make_model(config['model'],task,config['seed'],1).set_params(**case['summary']['best_params'],model__max_iter=cap)
    scoring='neg_root_mean_squared_error' if is_regression else 'roc_auc'
    with parallel_config(backend='loky',inner_max_num_threads=1):
        folds=Parallel(n_jobs=4)(delayed(evaluate_fold)(estimator,Xtr,ytr,train,valid,scoring) for train,valid in cv.split(Xtr,ytr))
    with threadpool_limits(limits=1):
        fitted,refit_messages=fit_with_diagnostics(clone(estimator),Xtr,ytr)
    score=float(np.mean([x['score'] for x in folds])); score=-score if is_regression else score
    original=case['summary']['validation_score']
    output=dict(case_id=case_id,dataset=config['dataset'],condition=config['condition'],seed=config['seed'],params=case['summary']['best_params'],
                original_max_iter=config['model_settings']['params']['max_iter'],diagnostic_max_iter=cap,
                original_validation_score=original,diagnostic_validation_score=score,score_change=score-original,
                relative_score_change_percent=100*(score-original)/abs(original),folds=folds,refit_warnings=refit_messages,
                refit_iterations=np.asarray(fitted['model'].n_iter_).tolist(),elapsed_seconds=time.perf_counter()-tick,
                test_set_evaluated=False,primary_results_replaced=False,
                interpretation='Fixed-configuration diagnostic only. Does not replay adaptive search or clear original primary-cohort warnings.')
    (OUT/f'retry_{case_id}_maxiter{cap}.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2),flush=True)
