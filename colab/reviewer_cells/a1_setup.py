import os, subprocess, sys, hashlib, json
def sh(c):
    print('$', c); r = subprocess.run(c, shell=True, text=True); assert r.returncode == 0, c
if not os.path.exists(WORK):
    sh(f'git clone -q {REPO_URL} {WORK}')
os.chdir(WORK)
if os.path.isdir('.git'): sh(f'git checkout -q {REPO_REF}')
sh('pip -q install -r env/release-requirements.txt')
os.environ['PYTHONPATH'] = WORK + '/src'; os.environ.pop('GATV_AGE_KEY', None)
