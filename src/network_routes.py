"""Fixed-route multi-OD network support backed by network_data/Arc.csv."""
import csv
import heapq
from pathlib import Path

ARC_FILE = Path(__file__).resolve().parent / "network_data" / "Arc.csv"

def load_arcs(path=ARC_FILE):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [(int(a), int(o), int(d), float(km)) for a, o, d, km in csv.reader(f)]

def shortest_route(origin, destination, arcs=None):
    arcs = load_arcs() if arcs is None else arcs
    graph = {}
    for arc, u, v, km in arcs: graph.setdefault(u, []).append((v, km, arc))
    queue=[(0.0, origin, [])]; best={origin:0.0}
    while queue:
        dist, u, route = heapq.heappop(queue)
        if u == destination: return route, dist
        if dist != best.get(u): continue
        for v, km, arc in graph.get(u, []):
            nd=dist+km
            if nd < best.get(v, float("inf")):
                best[v]=nd; heapq.heappush(queue,(nd,v,route+[arc]))
    raise ValueError(f"No route from {origin} to {destination}")

def overlap_ratio(route_a, route_b):
    a, b = set(route_a), set(route_b)
    return len(a & b) / max(1, min(len(a), len(b)))

if __name__ == "__main__":
    arcs=load_arcs()
    for od in ((0,18),(1,15),(6,17),(3,14)):
        route, km=shortest_route(*od, arcs)
        print({"od":od,"route":route,"distance_km":km})
