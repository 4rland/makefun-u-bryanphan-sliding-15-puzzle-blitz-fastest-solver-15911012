"""Optimal 15-puzzle solver: A* guided by additive pattern databases.

Heuristic: five partitions of the 15 tiles into three disjoint groups of
five.  For each group a precomputed table (tables.txt) holds, for every
placement of the group's tiles, how many moves of those tiles beyond their
Manhattan sum are unavoidable in the abstract puzzle where sliding a group
tile costs 1 and sliding any other tile costs 0 (minimised over the blank
position, so it never overshoots).  Summing the three groups of a partition
plus the total Manhattan distance is therefore a lower bound on the true
solution length, and the maximum over the five partitions is used.

A* with that admissible bound proves optimality: the goal is only accepted
when it is popped with the smallest f = g + h in the frontier.  The
frontier is a bucket queue keyed by (f, -g) since f is a small integer.
"""
import base64
import heapq
import lzma
import os
import sys

# Five partitions, each three disjoint groups of five tiles.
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

# MD[tile][cell] = Manhattan distance of tile from its home cell.
MD = tuple(
    tuple(abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4)
          for c in range(16)) if t else (0,) * 16
    for t in range(16))


def load_tables():
    """Unpack tables.txt into 15 byte tables indexed by tile positions.

    Layout: the 15 group tables concatenated, each entry the group's
    extra moves beyond Manhattan (an even number 0..8) halved and packed
    two per byte, the whole stream lzma-compressed and base64-encoded.
    A table is indexed by the five group tiles' cells in base 16.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'tables.txt'), 'rb') as fh:
        packed = lzma.decompress(base64.b64decode(fh.read()))
    hi = bytes((i >> 4) * 2 for i in range(256))
    lo = bytes((i & 15) * 2 for i in range(256))
    tables = []
    step = 1 << 19  # nibble-packed size of one 16**5-entry table
    for k in range(15):
        chunk = packed[k * step:(k + 1) * step]
        table = bytearray(1 << 20)
        table[0::2] = chunk.translate(hi)
        table[1::2] = chunk.translate(lo)
        tables.append(table)
    return tables


TABLES = load_tables()

# UPD[tile]: flat per-partition update info (table slot, index shift, table)
# for the group containing the tile in each of the five partitions.
UPD = [None] * 16
for _t in range(1, 16):
    _flat = []
    for _pi, _part in enumerate(PARTS):
        for _gi, _group in enumerate(_part):
            if _t in _group:
                _flat += [3 * _pi + _gi, 4 * _group.index(_t),
                          TABLES[3 * _pi + _gi]]
    UPD[_t] = tuple(_flat)
UPD = tuple(UPD)


def solve(board):
    """Fewest single-tile slides that solve one board (list of 16 ints)."""
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    idx = [0] * 15
    for pi, part in enumerate(PARTS):
        for gi, group in enumerate(part):
            v = 0
            for slot, t in enumerate(group):
                v |= pos[t] << (4 * slot)
            idx[3 * pi + gi] = v
    man = sum(MD[t][pos[t]] for t in range(1, 16))
    sums = [man + TABLES[3 * pi][idx[3 * pi]]
            + TABLES[3 * pi + 1][idx[3 * pi + 1]]
            + TABLES[3 * pi + 2][idx[3 * pi + 2]] for pi in range(5)]
    bint = 0
    for i, t in enumerate(board):
        bint |= t << (4 * i)
    # Node: (board int, blank cell, g, table indices, partition sums)
    nodes = [(bint, pos[0], 0, tuple(idx),
              sums[0], sums[1], sums[2], sums[3], sums[4])]
    h0 = max(sums)
    buckets = {h0 << 7: [0]}
    keys = [h0 << 7]
    seen = {bint: 0}
    while True:
        key = keys[0]
        bucket = buckets[key]
        nid = bucket.pop()
        if not bucket:
            heapq.heappop(keys)
        bint, blank, g, idx, s0, s1, s2, s3, s4 = nodes[nid]
        if g > seen.get(bint, 999):
            continue
        if s0 == 0:  # Manhattan sum zero: solved, and f was minimal
            return g
        ng = g + 1
        shb = 4 * blank
        for nb in NB[blank]:
            t = (bint >> (4 * nb)) & 15
            cbint = bint + (t << shb) - (t << (4 * nb))
            if seen.get(cbint, 999) <= ng:
                continue
            (k0, sh0, tab0, k1, sh1, tab1, k2, sh2, tab2,
             k3, sh3, tab3, k4, sh4, tab4) = UPD[t]
            d = blank - nb
            dm = MD[t][blank] - MD[t][nb]
            cidx = list(idx)
            old = cidx[k0]; new = old + (d << sh0); cidx[k0] = new
            cs0 = s0 + dm + tab0[new] - tab0[old]
            old = cidx[k1]; new = old + (d << sh1); cidx[k1] = new
            cs1 = s1 + dm + tab1[new] - tab1[old]
            old = cidx[k2]; new = old + (d << sh2); cidx[k2] = new
            cs2 = s2 + dm + tab2[new] - tab2[old]
            old = cidx[k3]; new = old + (d << sh3); cidx[k3] = new
            cs3 = s3 + dm + tab3[new] - tab3[old]
            old = cidx[k4]; new = old + (d << sh4); cidx[k4] = new
            cs4 = s4 + dm + tab4[new] - tab4[old]
            ch = cs0
            if cs1 > ch: ch = cs1
            if cs2 > ch: ch = cs2
            if cs3 > ch: ch = cs3
            if cs4 > ch: ch = cs4
            seen[cbint] = ng
            nodes.append((cbint, nb, ng, tuple(cidx),
                          cs0, cs1, cs2, cs3, cs4))
            key = ((ng + ch) << 7) - ng
            bucket = buckets.get(key)
            if bucket is None:
                buckets[key] = [len(nodes) - 1]
                heapq.heappush(keys, key)
            elif not bucket:
                bucket.append(len(nodes) - 1)
                heapq.heappush(keys, key)
            else:
                bucket.append(len(nodes) - 1)


def main():
    if os.path.isdir('/input'):
        names = sorted(os.listdir('/input'))
        if names:
            with open(os.path.join('/input', names[0]), 'rb') as fh:
                data = fh.read()
            nums = list(map(int, data.split()))
            out = '\n'.join(str(solve(nums[i:i + 16]))
                            for i in range(0, len(nums), 16)) + '\n'
            os.makedirs('/output', exist_ok=True)
            stem = names[0][:-3] if names[0].endswith('.in') else names[0]
            with open(os.path.join('/output', stem + '.out'), 'w') as fh:
                fh.write(out)
            return
    nums = list(map(int, sys.stdin.buffer.read().split()))
    sys.stdout.write('\n'.join(str(solve(nums[i:i + 16]))
                                for i in range(0, len(nums), 16)) + '\n')


if __name__ == '__main__':
    main()
