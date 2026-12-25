"""Menghasilkan semua tabel (hasil/hasil.json) dan grafik untuk laporan."""
import copy
import json
import statistics as st
import time

import matplotlib.pyplot as plt

import fuzzy
from ga import brute_force, jalankan_ga
from main import DIR, gambar, muat, rute_teks, siapkan
from search import cari

OUT = DIR / "hasil"
OUT.mkdir(exist_ok=True)
cfg = muat()
grid, jalur, jarak, prio = siapkan(cfg, "astar")
gen, w, H = list(cfg["posko"]), cfg["bobot_prioritas"], {}

H["cari"] = []
for a, b in [("G", "3"), ("G", "8"), ("1", "7"), ("2", "6"), ("7", "3")]:
    for algo in ["bfs", "dfs", "greedy", "astar"]:
        runs = [cari(grid, grid.titik[a], grid.titik[b], algo) for _ in range(10)]
        t = [r["waktu_ms"] for r in runs]
        H["cari"].append([f"{a}-{b}", algo, runs[0]["langkah"], runs[0]["biaya"],
                          runs[0]["diperiksa"], st.mean(t), st.stdev(t)])

H["fuzzy"] = [[a, r, fuzzy.prioritas(a, r)] for a, r in
              [(0, 0), (0, 50), (200, 0), (200, 50), (100, 25), (60, 15), (140, 35), (80, 45)]]
H["prio"] = prio

H["ga"] = []
for pop, pm in [(10, .05), (10, .3), (50, .05), (50, .3)]:
    for gens in [30]:
        f, t = [], []
        for seed in range(1, 6):
            t0 = time.perf_counter()
            f.append(jalankan_ga(gen, jarak, prio, w, {**cfg["ga"], "populasi": pop, "pm": pm,
                                                       "generasi": gens, "seed": seed})[0])
            t.append(time.perf_counter() - t0)
        H["ga"].append([pop, pm, gens, min(f), st.mean(f), st.stdev(f), st.mean(t)])

plt.figure(figsize=(7, 3.5))
H["dasar"] = []
for seed in range(1, 6):
    f, u, riw = jalankan_ga(gen, jarak, prio, w, {**cfg["ga"], "seed": seed})
    H["dasar"].append([seed, f, rute_teks(u)])
    plt.plot(riw[:40], label=f"seed {seed}")
plt.xlabel("Generasi"); plt.ylabel("Fitness terbaik"); plt.legend(); plt.tight_layout()
plt.savefig(OUT / "konvergensi.png", dpi=150); plt.close()

t0 = time.perf_counter()
bf, ub = brute_force(gen, jarak, prio, w)
H["bf"] = [bf, rute_teks(ub), time.perf_counter() - t0]
gambar(grid, jalur, ub, OUT / "rute.png")
gambar(grid, file=OUT / "peta.png")

H["ubah"] = []
for nama, ubah, tutup, algo in [
        ("Kondisi awal", {}, None, "astar"),
        ("P2: air 190 cm, rentan 48", {"2": {"air": 190, "rentan": 48}}, None, "astar"),
        ("P3: air 20 cm, rentan 3", {"3": {"air": 20, "rentan": 3}}, None, "astar"),
        ("Sel (14,8) ditutup", {}, (14, 8), "astar"),
        ("Jarak dari Greedy", {}, None, "greedy")]:
    c = copy.deepcopy(cfg)
    c["posko"].update(ubah)
    if tutup:
        r, k = tutup
        c["peta"][r] = c["peta"][r][:k] + "#" + c["peta"][r][k + 1:]
    _, _, d, p = siapkan(c, algo)
    f, u = brute_force(gen, d, p, w)
    rute = ["G", *u, "G"]
    H["ubah"].append([nama, f, sum(d[x, y] for x, y in zip(rute, rute[1:])), rute_teks(u)])

fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
for ax, (judul, himp, maks) in zip(axs, [("Ketinggian air (cm)", fuzzy.AIR, 200),
                                          ("Warga rentan (orang)", fuzzy.RENTAN, 50),
                                          ("Prioritas", fuzzy.PRIORITAS, 100)]):
    x = fuzzy.np.linspace(0, maks, 1001)
    for n, titik in himp.items():
        ax.plot(x, fuzzy.trapesium(x, *titik), label=n)
    ax.set_title(judul); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fuzzy.png", dpi=150)

n_obs = sum(b.count("#") for b in cfg["peta"])
H["rintangan"] = n_obs
(OUT / "hasil.json").write_text(json.dumps(H, indent=1))
print(json.dumps(H))
