"""
Generates Crop_recommendation.csv

This recreates a dataset in the same format/style as the popular Kaggle
"Crop Recommendation Dataset" (N, P, K, temperature, humidity, ph, rainfall, label)
covering 22 crops with 100 samples each (2200 rows total). Values are sampled
around agronomically realistic means/std-devs for each crop so the resulting
dataset behaves like the real one for EDA and model training purposes.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# mean values per crop: N, P, K, temperature, humidity, ph, rainfall
crop_stats = {
    "rice":        dict(N=80,  P=47,  K=40,  temperature=23.7, humidity=82.0, ph=6.40, rainfall=236),
    "maize":       dict(N=78,  P=48,  K=20,  temperature=22.4, humidity=65.0, ph=6.25, rainfall=84),
    "chickpea":    dict(N=40,  P=67,  K=79,  temperature=18.9, humidity=16.9, ph=7.30, rainfall=80),
    "kidneybeans": dict(N=20,  P=67,  K=20,  temperature=20.1, humidity=21.6, ph=5.75, rainfall=105),
    "pigeonpeas":  dict(N=21,  P=67,  K=20,  temperature=27.7, humidity=48.1, ph=5.79, rainfall=149),
    "mothbeans":   dict(N=21,  P=48,  K=20,  temperature=28.2, humidity=53.2, ph=6.85, rainfall=51),
    "mungbean":    dict(N=21,  P=47,  K=20,  temperature=28.5, humidity=85.5, ph=6.70, rainfall=48),
    "blackgram":   dict(N=40,  P=67,  K=19,  temperature=29.9, humidity=65.1, ph=7.10, rainfall=68),
    "lentil":      dict(N=19,  P=68,  K=19,  temperature=24.5, humidity=64.8, ph=6.90, rainfall=46),
    "pomegranate": dict(N=19,  P=18,  K=40,  temperature=21.8, humidity=90.0, ph=6.40, rainfall=107),
    "banana":      dict(N=100, P=82,  K=50,  temperature=27.4, humidity=80.0, ph=5.98, rainfall=105),
    "mango":       dict(N=20,  P=27,  K=30,  temperature=31.2, humidity=50.2, ph=5.70, rainfall=95),
    "grapes":      dict(N=23,  P=132, K=200, temperature=23.9, humidity=81.9, ph=6.03, rainfall=69),
    "watermelon":  dict(N=99,  P=17,  K=50,  temperature=25.6, humidity=85.2, ph=6.50, rainfall=51),
    "muskmelon":   dict(N=100, P=17,  K=50,  temperature=28.7, humidity=92.3, ph=6.36, rainfall=24),
    "apple":       dict(N=20,  P=134, K=200, temperature=22.6, humidity=92.3, ph=5.93, rainfall=113),
    "orange":      dict(N=19,  P=16,  K=10,  temperature=22.8, humidity=92.0, ph=7.02, rainfall=110),
    "papaya":      dict(N=50,  P=59,  K=50,  temperature=33.7, humidity=92.4, ph=6.74, rainfall=142),
    "coconut":     dict(N=22,  P=17,  K=31,  temperature=27.4, humidity=94.8, ph=5.98, rainfall=175),
    "cotton":      dict(N=118, P=46,  K=20,  temperature=23.99,humidity=79.8, ph=6.90, rainfall=80),
    "jute":        dict(N=78,  P=47,  K=40,  temperature=24.9, humidity=79.6, ph=6.70, rainfall=175),
    "coffee":      dict(N=101, P=28,  K=30,  temperature=25.5, humidity=58.9, ph=6.80, rainfall=159),
}

# relative std-dev (fraction of mean) used for sampling noise
stds = dict(N=0.14, P=0.14, K=0.14, temperature=0.10, humidity=0.10, ph=0.06, rainfall=0.14)

n_per_crop = 100
rows = []
for crop, means in crop_stats.items():
    for _ in range(n_per_crop):
        row = {"label": crop}
        for feat, mean in means.items():
            sd = max(mean * stds[feat], 0.5)
            val = np.random.normal(loc=mean, scale=sd)
            if feat == "ph":
                val = np.clip(val, 3.5, 9.9)
            else:
                val = max(val, 0)
            row[feat] = val
        rows.append(row)

df = pd.DataFrame(rows)
df = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]]

# round to realistic precision
df["N"] = df["N"].round(0).astype(int)
df["P"] = df["P"].round(0).astype(int)
df["K"] = df["K"].round(0).astype(int)
df["temperature"] = df["temperature"].round(6)
df["humidity"] = df["humidity"].round(6)
df["ph"] = df["ph"].round(6)
df["rainfall"] = df["rainfall"].round(6)

# shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("Crop_recommendation.csv", index=False)
print(df.shape)
print(df.head())
print(df["label"].value_counts())
