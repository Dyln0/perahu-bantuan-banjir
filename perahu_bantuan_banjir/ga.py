"""Genetic Algorithm untuk urutan kunjungan, serta brute force pembanding."""
import itertools
import random


def fitness(urutan, jarak, prio, w):
    """biaya total + w * jumlah(prioritas * biaya kumulatif saat tiba) / 100. Makin kecil makin baik."""
    posisi, tempuh, tunggu = "G", 0, 0.0
    for p in urutan:
        tempuh += jarak[posisi, p]
        tunggu += prio[p] * tempuh
        posisi = p
    return tempuh + jarak[posisi, "G"] + w * tunggu / 100


def pmx(a, b, rng):
    """Partially Mapped Crossover: anak selalu permutasi valid."""
    i, j = sorted(rng.sample(range(len(a)), 2))
    anak = [None] * len(a)
    anak[i:j + 1] = a[i:j + 1]
    for k in range(i, j + 1):
        if b[k] not in anak:
            pos = k
            while anak[pos] is not None:
                pos = b.index(a[pos])
            anak[pos] = b[k]
    return [b[k] if v is None else v for k, v in enumerate(anak)]


def jalankan_ga(gen, jarak, prio, w, p):
    rng = random.Random(p["seed"])
    nilai = lambda u: fitness(u, jarak, prio, w)
    pop = [rng.sample(gen, len(gen)) for _ in range(p["populasi"])]
    riwayat = []
    for _ in range(p["generasi"]):
        pop.sort(key=nilai)
        riwayat.append(nilai(pop[0]))
        baru = [u[:] for u in pop[:p["elit"]]]                   # elitism
        while len(baru) < p["populasi"]:
            a = min(rng.sample(pop, p["turnamen"]), key=nilai)   # seleksi turnamen
            b = min(rng.sample(pop, p["turnamen"]), key=nilai)
            anak = pmx(a, b, rng) if rng.random() < p["pc"] else a[:]
            if rng.random() < p["pm"]:                           # mutasi inversi
                i, j = sorted(rng.sample(range(len(anak)), 2))
                anak[i:j + 1] = anak[i:j + 1][::-1]
            baru.append(anak)
        pop = baru
    terbaik = min(pop, key=nilai)
    return nilai(terbaik), terbaik, riwayat


def brute_force(gen, jarak, prio, w):
    terbaik = min(itertools.permutations(gen), key=lambda u: fitness(u, jarak, prio, w))
    return fitness(terbaik, jarak, prio, w), list(terbaik)
