import os
print("MOUNTED" if os.path.ismount("/content/drive") else "NOT_MOUNTED")
