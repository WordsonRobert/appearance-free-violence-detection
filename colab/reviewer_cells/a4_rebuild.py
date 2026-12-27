import time; t = time.time()
sh('python scripts/make_results.py')
print(f'rebuild took {time.time() - t:.0f} s')
diff = subprocess.run('git diff --stat -- results/tables/*.csv', shell=True, capture_output=True, text=True).stdout
print('tables byte-identical to the committed ones:', 'PASS' if not diff.strip() else 'FAIL\n' + diff)
