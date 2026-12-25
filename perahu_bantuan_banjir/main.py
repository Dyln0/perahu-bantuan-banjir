"""Program utama: Perahu Penyalur Bantuan Banjir.
Contoh:  python main.py --algo greedy --ubah 2=190,48 --tutup 4,3
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from fuzzy import prioritas
from ga import brute_force, jalankan_ga
from search import Grid, cari

DIR = Path(__file__).parent


def muat(path=DIR / "config.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def siapkan(cfg, algo):
    grid = Grid(cfg["peta"], cfg["biaya"])
    jalur = {}
    for a, pa in grid.titik.items():
        for b, pb in grid.titik.items():
            if a != b:
                jalur[a, b] = cari(grid, pa, pb, algo)
                if jalur[a, b] is None:
                    raise SystemExit(f"Tidak ada jalur dari {a} ke {b}. Periksa rintangan.")
    jarak = {k: v["biaya"] for k, v in jalur.items()}
    prio = {k: prioritas(v["air"], v["rentan"]) for k, v in cfg["posko"].items()}
    return grid, jalur, jarak, prio


def rute_teks(urutan):
    return "G -> " + " -> ".join("P" + p for p in urutan) + " -> G"


def gambar(grid, jalur=None, urutan=None, file=None):
    warna = {"#": "#333333", "~": "#9ecae1", "!": "#fdae6b"}
    fig, ax = plt.subplots(figsize=(7, 7))
    for r, baris in enumerate(grid.peta):
        for c, ch in enumerate(baris):
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fc=warna.get(ch, "white"), ec="#bbbbbb"))
    if urutan:
        rute = ["G", *urutan, "G"]
        for i, (a, b) in enumerate(zip(rute, rute[1:])):
            ys, xs = zip(*jalur[a, b]["jalur"])
            ax.plot(xs, ys, lw=2.5, alpha=.7, color=plt.cm.tab10(i))
    for n, (r, c) in grid.titik.items():
        ax.text(c, r, n if n == "G" else "P" + n, ha="center", va="center", weight="bold",
                color="white", bbox=dict(fc="#1b7837" if n == "G" else "#b2182b", ec="none"))
    ax.set(xlim=(-.5, grid.C - .5), ylim=(grid.R - .5, -.5), aspect="equal",
           xticks=range(grid.C), yticks=range(grid.R),
           title="Hitam: rintangan | Biru: arus deras (3) | Jingga: puing (5)")
    fig.tight_layout()
    if file:
        fig.savefig(file, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["bfs", "dfs", "greedy", "astar"])
    ap.add_argument("--ubah", action="append", default=[], metavar="NO=AIR,RENTAN")
    ap.add_argument("--tutup", action="append", default=[], metavar="BARIS,KOLOM")
    ap.add_argument("--tanpa-gambar", action="store_true")
    a = ap.parse_args()
    cfg = muat()
    algo = a.algo or cfg["algoritma"]
    for u in a.ubah:
        no, nilai = u.split("=")
        air, rentan = map(float, nilai.split(","))
        cfg["posko"][no] = {"air": air, "rentan": rentan}
    for t in a.tutup:
        r, c = map(int, t.split(","))
        baris = cfg["peta"][r]
        if baris[c] == "G" or baris[c].isdigit():
            raise SystemExit("Gudang atau posko tidak boleh ditutup.")
        cfg["peta"][r] = baris[:c] + "#" + baris[c + 1:]

    grid, jalur, jarak, prio = siapkan(cfg, algo)
    print(f"Algoritma pencarian: {algo}")
    for p, v in cfg["posko"].items():
        print(f"P{p}: air={v['air']} cm, rentan={v['rentan']} orang -> prioritas {prio[p]:.2f}")
    nilai, urutan, _ = jalankan_ga(list(cfg["posko"]), jarak, prio, cfg["bobot_prioritas"], cfg["ga"])
    print("\nUrutan GA :", rute_teks(urutan))
    print(f"Fitness   : {nilai:.2f}")
    rute = ["G", *urutan, "G"]
    for x, y in zip(rute, rute[1:]):
        h = jalur[x, y]
        print(f"  {x}->{y}: langkah={h['langkah']} biaya={h['biaya']} "
              f"diperiksa={h['diperiksa']} waktu={h['waktu_ms']:.3f} ms\n    jalur={h['jalur']}")
    print("Total biaya:", sum(jarak[x, y] for x, y in zip(rute, rute[1:])))
    bf, ub = brute_force(list(cfg["posko"]), jarak, prio, cfg["bobot_prioritas"])
    print(f"Brute force: {bf:.2f}  {rute_teks(ub)}")
    if not a.tanpa_gambar:
        gambar(grid, jalur, urutan)


if __name__ == "__main__":
    main()
