"""BFS, DFS, Greedy Best-First, dan A* pada grid empat arah."""
import heapq
import time
from collections import deque


class Grid:
    def __init__(self, peta, biaya):
        self.peta = [list(b) for b in peta]
        self.R, self.C = len(peta), len(peta[0])
        self.biaya = biaya
        self.c_min = min(biaya.values())
        self.titik = {ch: (r, c) for r, b in enumerate(peta)
                      for c, ch in enumerate(b) if ch == "G" or ch.isdigit()}

    def cost(self, sel):
        # G dan nomor posko dianggap jalan normal
        return self.biaya.get(self.peta[sel[0]][sel[1]], self.biaya["."])

    def tetangga(self, sel):
        r, c = sel
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            x, y = r + dr, c + dc
            if 0 <= x < self.R and 0 <= y < self.C and self.peta[x][y] != "#":
                yield (x, y)


def cari(grid, awal, tujuan, algo="astar"):
    """Mengembalikan dict jalur, langkah, biaya, diperiksa, waktu_ms (None jika buntu)."""
    t0 = time.perf_counter()

    def h(s):  # Manhattan x biaya terkecil (admissible)
        return (abs(s[0] - tujuan[0]) + abs(s[1] - tujuan[1])) * grid.c_min

    induk, g = {awal: None}, {awal: 0}
    diperiksa, urut = set(), 0
    if algo in ("bfs", "dfs"):
        frontier = deque([awal])
    else:
        frontier = [(h(awal), h(awal), 0, awal)]

    while frontier:
        if algo == "bfs":
            s = frontier.popleft()
        elif algo == "dfs":
            s = frontier.pop()
        else:
            s = heapq.heappop(frontier)[3]
        if s in diperiksa:
            continue
        diperiksa.add(s)
        if s == tujuan:
            jalur = []
            while s is not None:
                jalur.append(s)
                s = induk[s]
            jalur.reverse()
            return {"jalur": jalur, "langkah": len(jalur) - 1,
                    "biaya": sum(grid.cost(p) for p in jalur[1:]),
                    "diperiksa": len(diperiksa),
                    "waktu_ms": (time.perf_counter() - t0) * 1000}
        for n in grid.tetangga(s):
            if n in diperiksa:
                continue
            baru = g[s] + grid.cost(n)
            if algo == "astar":
                if n in g and baru >= g[n]:
                    continue
            elif algo in ("bfs", "greedy") and n in g:
                continue
            g[n], induk[n] = baru, s
            urut += 1
            if algo in ("bfs", "dfs"):
                frontier.append(n)
            else:
                f = h(n) if algo == "greedy" else baru + h(n)
                heapq.heappush(frontier, (f, h(n), urut, n))
    return None
