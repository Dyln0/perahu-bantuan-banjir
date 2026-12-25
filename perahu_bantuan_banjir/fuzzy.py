"""Fuzzy Mamdani (AND=min, agregasi=max, defuzzifikasi=centroid), ditulis dengan NumPy."""
import numpy as np


def trapesium(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    naik = (x - a) / (b - a) if b > a else (x >= a).astype(float)
    turun = (d - x) / (d - c) if d > c else (x <= d).astype(float)
    return np.clip(np.minimum(naik, turun), 0, 1)


AIR = {"rendah": (0, 0, 40, 80), "sedang": (50, 100, 100, 150), "tinggi": (120, 160, 200, 200)}
RENTAN = {"sedikit": (0, 0, 10, 20), "sedang": (12, 25, 25, 38), "banyak": (30, 40, 50, 50)}
PRIORITAS = {"rendah": (0, 0, 20, 45), "sedang": (30, 50, 50, 70), "tinggi": (55, 80, 100, 100)}
ATURAN = [  # (ketinggian air, warga rentan, prioritas)
    ("rendah", "sedikit", "rendah"), ("rendah", "sedang", "rendah"), ("rendah", "banyak", "sedang"),
    ("sedang", "sedikit", "rendah"), ("sedang", "sedang", "sedang"), ("sedang", "banyak", "tinggi"),
    ("tinggi", "sedikit", "sedang"), ("tinggi", "sedang", "tinggi"), ("tinggi", "banyak", "tinggi"),
]
SEMESTA = np.linspace(0, 100, 1001)


def prioritas(air, rentan):
    air, rentan = min(max(air, 0), 200), min(max(rentan, 0), 50)
    hasil = np.zeros_like(SEMESTA)
    for a, r, p in ATURAN:
        kuat = min(trapesium(air, *AIR[a]), trapesium(rentan, *RENTAN[r]))
        hasil = np.maximum(hasil, np.minimum(kuat, trapesium(SEMESTA, *PRIORITAS[p])))
    return float((SEMESTA * hasil).sum() / hasil.sum())
