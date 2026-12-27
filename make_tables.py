"""Regenerate tables.txt from scratch (not needed to run main.py).

For each group of five tiles, run a 0-1 BFS over the abstract puzzle
(blank cell + the five tiles' cells) starting from every goal state
(group tiles home, blank anywhere else).  Sliding a group tile costs 1,
sliding any other tile costs 0, so the abstract distance of a placement
is a lower bound on how many times those tiles must move.  The stored
value for a placement is that distance minimised over the blank cell,
minus the group's Manhattan sum (always an even number 0..8), halved
and packed two entries per byte; placements with repeated cells are
never queried and stored as 0.  The 15 tables are concatenated,
lzma-compressed and base64-encoded into tables.txt.
"""
import base64
import lzma
from collections import deque

PARTS = (
    ((1, 2, 5, 6, 10), (3, 4, 7, 8, 12), (9, 11, 13, 14, 15)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
    ((1, 2, 5, 9, 13), (3, 6, 7, 10, 14), (4, 8, 11, 12, 15)),
    ((1, 2, 5, 6, 7), (3, 4, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 3, 6, 7), (9, 10, 13, 14, 15), (4, 5, 8, 11, 12)),
)
NB = ((1, 4), (0, 2, 5), (1, 3, 6), (2, 7),
      (0, 5, 8), (1, 4, 6, 9), (2, 5, 7, 10), (3, 6, 11),
      (4, 9, 12), (5, 8, 10, 13), (6, 9, 11, 14), (7, 10, 15),
      (8, 13), (9, 12, 14), (10, 13, 15), (11, 14))
MD = tuple(
    tuple(abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4)
          for c in range(16)) if t else (0,) * 16
    for t in range(16))


def group_table(group):
    dist = [-1] * (1 << 24)
    goal = 0
    for slot, t in enumerate(group):
        goal |= (t - 1) << (4 + 4 * slot)
    queue = deque()
    for b in range(16):
        if b + 1 not in group:
            dist[goal | b] = 0
            queue.append(goal | b)
    while queue:
        s = queue.popleft()
        d = dist[s]
        b = s & 15
        cells = [(s >> (4 + 4 * i)) & 15 for i in range(5)]
        for nb in NB[b]:
            if nb in cells:
                slot = cells.index(nb)
                ns = (s & ~(15 << (4 + 4 * slot)) & ~15) \
                    | (b << (4 + 4 * slot)) | nb
                nd = d + 1
            else:
                ns = (s & ~15) | nb
                nd = d
            if dist[ns] < 0 or nd < dist[ns]:
                dist[ns] = nd
                if nd == d:
                    queue.appendleft(ns)
                else:
                    queue.append(ns)
    extra = bytearray(1 << 20)
    for idx in range(1 << 20):
        cells = [(idx >> (4 * i)) & 15 for i in range(5)]
        if len(set(cells)) < 5:
            continue
        best = min(dist[(idx << 4) | b] for b in range(16)
                   if b not in cells)
        man = sum(MD[group[i]][cells[i]] for i in range(5))
        extra[idx] = (best - man) // 2
    return bytes((extra[i] << 4) | extra[i + 1]
                 for i in range(0, len(extra), 2))


if __name__ == '__main__':
    packed = b''.join(group_table(group)
                       for part in PARTS for group in part)
    with open('tables.txt', 'wb') as fh:
        fh.write(base64.b64encode(lzma.compress(packed, preset=6)))
        fh.write(b'\n')
