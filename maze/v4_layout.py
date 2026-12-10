"""Seeded radial maze with orthogonal walkable corridors on a circular footprint."""
from collections import deque
from dataclasses import dataclass
import heapq
import math

import numpy as np

from .world import MOVES


@dataclass(frozen=True)
class Layout:
    board: np.ndarray
    zones: np.ndarray
    radius: float
    glade: int
    gates: tuple
    starts: tuple
    key: tuple
    exit: tuple
    slots: tuple


def neighbors(p):
    return ((p[0] + dy, p[1] + dx) for dy, dx in MOVES[1:])


def region(y, x, radius):
    length = math.hypot(y, x)
    if length < radius * .52:
        return 1
    if length < radius * .73:
        return 2
    return 3 + int(((math.atan2(x, -y) + math.pi / 8) % math.tau) / (math.pi / 4))


def generate(size, seed, *, training_modules=False, outer_modules=False):
    rng = np.random.default_rng(seed)
    center = size // 2
    radius = center - .65
    glade = 2 if size >= 25 else 1
    # Lattice aligned with the four axial access tunnels.
    nodes = {(y, x) for y in range(-center, center+1, 2)
             for x in range(-center, center+1, 2)
             if math.hypot(y, x) <= radius-1 and max(abs(y), abs(x)) > glade}
    if center % 2:
        nodes = {(y, x) for y in range(-center+1, center, 2)
                 for x in range(-center+1, center, 2)
                 if math.hypot(y, x) <= radius-1 and max(abs(y), abs(x)) > glade}
    board = np.zeros((size, size), np.uint8)
    zones = np.full_like(board, 255)
    for y in range(-center, center+1):
        for x in range(-center, center+1):
            if math.hypot(y, x) <= radius:
                zones[center+y, center+x] = (0 if max(abs(y), abs(x)) <= glade
                                             else region(y, x, radius))
    board[zones == 0] = 1
    def seal(p):
        return max(map(abs,p)) == glade+1 and 0 < min(map(abs,p)) <= glade

    links = []
    for y, x in sorted(nodes):
        a = region(y, x, radius)
        for dy, dx in ((0, 2), (2, 0)):
            target = y+dy, x+dx
            mid = y+dy//2, x+dx//2
            if target not in nodes or seal(mid):
                continue
            b = region(*target, radius)
            if a != b and a >= 3 and b >= 3 and math.hypot(*mid) > radius*.83:
                continue
            # A few radial links join the zones. Outer partitions run to the perimeter.
            links.append((max(a, b) != min(a, b), float(rng.random()), (y,x), target, mid, a,b))
    parent = {p:p for p in nodes}

    def root(p):
        while parent[p] != p:
            p = parent[p]
        return p

    def global_pos(p):
        return p[0]+center, p[1]+center

    chosen = set()
    for boundary, chance, p, q, mid, a, b in sorted(links):
        first, second = root(p), root(q)
        if first != second:
            parent[first] = second
            chosen.add(mid)
        elif chance < (.39 if a == b == 2 else .23 if not boundary else .12):
            chosen.add(mid)
    # Four independent edge gates. The threshold cell stays walkable on either side.
    gates = []
    for dy, dx in MOVES[1:]:
        inner = dy*glade, dx*glade
        outer = dy*(glade+1), dx*(glade+1)
        end = glade+1 if glade % 2 else glade+2
        for j in range(glade+1,end+1):
            chosen.add((dy*j,dx*j))
        gates.append((global_pos(inner),global_pos(outer)))

    for p in nodes | chosen:
        board[global_pos(p)] = 1
    seen = flood(board,(center,center))
    for y,x in np.argwhere(board):
        if (y,x) not in seen:
            board[y,x] = 0
    # Only two opposite lattice endpoints are needed for opening a module.
    slots = tuple(sorted({global_pos(mid) for _,_,p,q,mid,a,b in links
                         if (a == b == 1 or training_modules and a <= 2 and b <= 2
                             or outer_modules and (a <= 2 or b <= 2 or a == b))
                         and max(map(abs,mid)) > glade+1
                         and global_pos(p) in seen and global_pos(q) in seen}))
    outer = sorted({global_pos(p) for p in nodes if global_pos(p) in seen
                    and region(*p,radius)>=3})
    if len(outer) < 2:
        outer = sorted(seen.keys() - {tuple(p) for p in np.argwhere(zones==0)})
    far = flood(board,(center,center))
    key = outer[int(rng.integers(len(outer)))]
    options = [p for p in outer if zones[p]!=zones[key]] or [p for p in outer if p!=key]
    # Place the exit in an outside-facing maintenance stall where possible.
    options.sort(key=lambda p:(sum(q in seen for q in neighbors(p)), -far[p], p))
    exit_ = options[int(rng.integers(max(1,len(options)//3)))]
    starts = [(center+dy,center+dx) for dy,dx in MOVES[1:]]
    rng.shuffle(starts)
    return Layout(board,zones,radius,glade,tuple(gates),tuple(starts),key,exit_,slots)


def floor(board,p):
    y,x = p
    return 0 <= y < board.shape[0] and 0 <= x < board.shape[1] and bool(board[p])


def flood(board,start,allowed=None):
    queue = deque([start])
    result = {start:0}
    while queue:
        p = queue.popleft()
        for q in neighbors(p):
            if q not in result and floor(board,q) and (allowed is None or allowed(p,q)):
                result[q] = result[p]+1
                queue.append(q)
    return result


def gate_edges(layout):
    return frozenset(frozenset(edge) for edge in layout.gates)


def earliest(board, start, tick, rules, gates, target=None):
    """Earliest arrival on a FIFO graph. Crossing gets the phase of its departure."""
    arrivals = {start:tick}
    parents = {}
    heap = [(tick,start)]
    while heap:
        time,p = heapq.heappop(heap)
        if time != arrivals[p]:
            continue
        if p == target:
            break
        for q in neighbors(p):
            if not floor(board,q):
                continue
            departure = time
            if rules.gates and time % rules.ticks >= rules.daylight and frozenset((p,q)) in gates:
                departure += rules.ticks-time%rules.ticks
            if departure+1 < arrivals.get(q, math.inf):
                arrivals[q] = departure+1
                parents[q] = p
                heapq.heappush(heap,(departure+1,q))
    return arrivals, parents
