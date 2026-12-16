import time

import numpy as np
import pandas as pd
import requests

URL = "http://127.0.0.1:8001/predict"
df = pd.read_csv("data/bank-additional-full.csv", sep=";")
row = df.iloc[32950]
features = ["age", "job", "marital", "education", "default", "housing",
            "loan", "contact", "month", "day_of_week", "campaign", "pdays",
            "previous", "poutcome", "emp.var.rate", "cons.price.idx",
            "cons.conf.idx", "euribor3m", "nr.employed"]
payload = {}
for c in features:
    v = row[c]
    if hasattr(v, "item"):
        v = v.item()
    payload[c] = v

for _ in range(5):
    requests.post(URL, json=payload)

times = []
for _ in range(100):
    start = time.perf_counter()
    r = requests.post(URL, json=payload)
    times.append((time.perf_counter() - start) * 1000)
    assert r.status_code == 200

times = np.array(times)
print(f"p50 = {np.percentile(times, 50):.1f} ms")
print(f"p95 = {np.percentile(times, 95):.1f} ms")
print("probability:", r.json())