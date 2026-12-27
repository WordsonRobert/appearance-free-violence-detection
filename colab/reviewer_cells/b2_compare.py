import glob, pandas as pd
sys.path.insert(0, WORK + '/src'); sys.path.insert(0, WORK + '/scripts')
from vio.integrity.ledger import live_entries
from vio.eval.metrics import auroc
E = live_entries('ledger/ledger.jsonl')
ref = [e for e in E if e.get('kind') == 'tune_pg' and e.get('status') == 'ok' and e['config'].get('model') == 'CIGN3D'
       and e['config'].get('protocol') == 'rwf'][-1]
logged = ref['result']['val_auroc_per_seed'][6]  # tuning pack order c1..c4 x seeds 0-2 -> c3 seed 0 = index 6
new = [e for e in E if e.get('kind') == 'train_pg' and 'reviewer' in e['job_id']][-1]
print('validation AUROC: logged (c3, seed 0)', round(logged, 4), '| retrained', new['result']['val_auroc_mean'])
t = pd.read_parquet(glob.glob(f"runs/{new['job_id']}/test_scores.parquet")[0])
lab = pd.read_parquet('release/labels/rwf2000_test_labels.parquet').set_index('clip_id').label
print('RWF-2000 test AUROC of the retrained seed:', round(auroc(lab.loc[t.clip_id].to_numpy(), t.prob.to_numpy()), 4))
print('Note: one seed on different hardware/software; compare with the per-seed spread in T2 (seed mean ± SD).')
