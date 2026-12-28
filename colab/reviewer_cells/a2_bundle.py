def fetch(url, name):
    dst = f'/content/{name}'
    if url and not os.path.exists(dst):
        sh(f'curl -sSL -o {dst} "{url}"')
    assert os.path.exists(dst), f'{name} missing: set its URL or upload it to /content'
    return dst
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
tb = fetch(TABLES_BUNDLE_URL, 'gat_tables_bundle.tar.gz')
man = json.load(open('results/release_manifest.json')) if os.path.exists('results/release_manifest.json') else None
if man: print('bundle sha256', 'PASS' if sha256(tb) == man['tables']['sha256'] else 'FAIL')
sh(f'tar -xzf {tb} -C {WORK}')
