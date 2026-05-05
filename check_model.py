import os
import time

path = "best_model.pth"

if os.path.exists(path):
    t = os.path.getmtime(path)
    print("Last modified time:", time.ctime(t))
else:
    print("❌ Model file not found")