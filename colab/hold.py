# Runs as a kernel cell for the whole session: keeps the Colab kernel BUSY while the detached worker is alive,
# printing a heartbeat every 5 min. Ends when the worker exits.
import os
import time

pid = open("/content/out/worker.pid").read().strip()
while os.path.exists(f"/proc/{pid}"):
    print(time.strftime("%H:%M:%S"), "worker alive", flush=True)
    time.sleep(300)
print("HOLD_END worker exited", flush=True)
