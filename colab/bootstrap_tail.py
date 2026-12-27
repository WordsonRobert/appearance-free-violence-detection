import os
import subprocess
p = "/content/out/bootstrap.log"
print(open(p).read()[-6000:] if os.path.exists(p) else "(no log)")
pid = subprocess.run("pgrep -f '/content/bootstra[p].py'", shell=True, capture_output=True, text=True).stdout.split()
if not pid and os.path.exists(p) and "WORKER_STARTED" not in open(p).read():
    print("BOOTSTRAP_EXIT")
