import torch; assert torch.cuda.is_available(), 'needs a GPU runtime'
rb = fetch(RETRAIN_BUNDLE_URL, 'gat_retrain_bundle.tar.gz'); sh(f'tar -xzf {rb} -C {WORK}')
t = time.time()
r = subprocess.run('python scripts/train_pg.py --model cign3d --rung L8 --protocol rwf --seeds 0 --tcfg c3 '
                   '--pack-size 1 --score-test --tag=-reviewer', shell=True, capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:]); assert r.returncode == 0
print(f'retrain took {time.time() - t:.0f} s')
