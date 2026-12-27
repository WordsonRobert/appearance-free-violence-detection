sh('python scripts/verify_ledger.py')
out = subprocess.run('python scripts/merkle_sealed.py --check', shell=True, capture_output=True, text=True).stdout
chk = json.loads([l for l in out.splitlines() if l.startswith('{')][-1])
committed = json.load(open('results/sealed/merkle.json'))['root']
print('Merkle root', chk['root'], 'PASS' if chk['root'] == committed and chk['problems'] == 0 else 'FAIL')
