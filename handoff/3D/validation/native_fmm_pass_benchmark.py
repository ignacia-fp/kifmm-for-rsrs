"""Native Helmholtz pass timings, with geometric interaction-list counts."""
import argparse
from collections import Counter
import ctypes as ct
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import bempp_cl.api as api
from bempp_cl.api.fmm.kifmm import KifmmInterface
from bempp_cl.api.fmm.exafmm import ExafmmInterface
import numpy as np


class Entry(ct.Structure):
    _fields_ = [("tag", ct.c_int), ("level", ct.c_uint64), ("milliseconds", ct.c_uint64)]


class Times(ct.Structure):
    _fields_ = [("entries", ct.POINTER(Entry)), ("length", ct.c_size_t)]


class Keys(ct.Structure):
    _fields_ = [("length", ct.c_size_t), ("data", ct.POINTER(ct.c_uint64))]


class Coordinates(ct.Structure):
    _fields_ = [("length", ct.c_size_t), ("data", ct.c_void_p), ("scalar", ct.c_int)]


PASSES = ("P2M", "M2M", "M2L", "L2L", "L2P", "P2P")
NEIGHBORS = tuple(product((-1, 0, 1), repeat=3))


def adjacent(key):
    l, x, y, z = key
    return ((l, x+i, y+j, z+k) for i, j, k in NEIGHBORS)


def parent(key):
    l, x, y, z = key
    return l-1, x//2, y//2, z//2


def children(key):
    l, x, y, z = key
    return ((l+1, 2*x+i, 2*y+j, 2*z+k) for i, j, k in product((0, 1), repeat=3))


def decode_morton(value):
    value = int(value)
    level = value & 0x7fff
    code = value >> 15
    xyz = tuple(sum(((code >> (3*b+axis)) & 1) << b for b in range(16)) >> (16-level)
                for axis in (2, 1, 0))
    return (level, *xyz)


def kifmm_counts(interface):
    lib = interface._lib
    pointer = type(interface._fmm)
    def keys(name):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = [pointer], ct.POINTER(Keys)
        raw = fn(interface._fmm).contents
        return {decode_morton(raw.data[i]): int(raw.data[i]) for i in range(raw.length)}
    source, target = keys("keys_source_tree"), keys("keys_target_tree")
    sl, tl = keys("leaves_source_tree"), keys("leaves_target_tree")
    def occupancy(leaves, name):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = [pointer, ct.c_uint64], ct.POINTER(Coordinates)
        return {key: fn(interface._fmm, value).contents.length//3 for key, value in leaves.items()}
    sc = occupancy(sl, "coordinates_source_tree")
    tc = occupancy(tl, "coordinates_target_tree")
    if sum(sc.values()) != interface.number_of_source_points or sum(tc.values()) != interface.number_of_target_points:
        raise RuntimeError("Leaf occupancy does not reproduce point count")
    pairs = sum(nt*sc.get(s, 0) for t, nt in tc.items() for s in adjacent(t))
    box_pairs = sum(bool(nt and sc.get(s, 0)) for t, nt in tc.items() for s in adjacent(t))
    # Mathematical same-level M2L list, not the number of FFT batch operations.
    m2l = 0
    parent_pairs = 0
    for t in target:
        if t[0] < 2:
            continue
        near = set(adjacent(t))
        m2l += sum(s in source and s not in near for p in adjacent(parent(t)) for s in children(p))
    for t in {parent(key) for key in target if key[0] >= 2}:
        parent_pairs += sum(p != t and p in source for p in adjacent(t))
    return dict(sourceBoxes=len(source), targetBoxes=len(target), sourceLeaves=len(sl), targetLeaves=len(tl),
                occupiedSourceLeaves=sum(n>0 for n in sc.values()), occupiedTargetLeaves=sum(n>0 for n in tc.values()),
                sourceDepth=max(k[0] for k in sl), targetDepth=max(k[0] for k in tl),
                p2pParticlePairs=pairs, p2pOccupiedBoxPairs=box_pairs, m2lGeometricChildPairs=m2l,
                m2lGeometricParentPairs=parent_pairs,
                m2mTreeEdges=len(source)-1, l2lTreeEdges=len(target)-1)


def exafmm_counts(interface, order):
    # Reconstruct lists from exposed tree nodes using build_list.h's rules.
    nodes = interface._tree.nodes
    root = min(nodes, key=lambda n: n.level)
    center = np.asarray([root.x[i] for i in range(3)])
    radius = root.r
    tree = {}
    for node in nodes:
        level = int(node.level)
        pos = np.asarray([node.x[i] for i in range(3)])
        ijk = np.rint((pos-center+radius)/(2*radius/(2**level))-.5).astype(int)
        tree[level, *map(int, ijk)] = (bool(node.is_leaf), int(node.nsrcs), int(node.ntrgs))
    nsurf = 6*order*order-12*order+8
    counts = Counter()
    for t, (leaf, ns, nt) in tree.items():
        if t[0] == 0:
            continue
        _, tx, ty, tz = t
        def register(kind, s):
            counts[kind+"BoxPairs"] += 1
            if kind == "p2p":
                counts["p2pParticlePairs"] += nt*tree[s][1]
        for s in adjacent(t):
            if s not in tree:
                continue
            sl, sn, _ = tree[s]
            if leaf and sl:
                register("p2p", s)
            elif not leaf and not sl and s != t:
                register("m2lParent", s)
            elif leaf and not sl:
                for child in children(s):
                    if child not in tree:
                        continue
                    cn = tree[child]
                    d = max(abs(2*child[i]-4*t[i]-1) for i in (1,2,3))
                    if d <= 3 or (d == 5 and cn[0] and cn[1] <= nsurf):
                        register("p2p", child)
                    elif d == 5:
                        register("m2p", child)
        for s in adjacent(parent(t)):
            if s not in tree or not tree[s][0]:
                continue
            distance = max(abs(4*s[i]+1-2*t[i]) for i in (1,2,3))
            if leaf and distance <= 3:
                # P2P0_Type contains exactly relative offsets with max abs 3.
                if distance == 3:
                    register("p2p", s)
            elif distance == 5:
                register("p2p" if leaf and nt <= nsurf else "p2l", s)
    # A root-only tree has its self interaction in the direct list.
    if len(tree) == 1:
        counts["p2pBoxPairs"] = 1
        counts["p2pParticlePairs"] = root.nsrcs*root.ntrgs
    return dict(sourceBoxes=len(tree), targetBoxes=len(tree), sourceLeaves=sum(v[0] for v in tree.values()),
                targetLeaves=sum(v[0] for v in tree.values()), sourceDepth=max(k[0] for k in tree),
                targetDepth=max(k[0] for k in tree), m2mTreeEdges=len(tree)-1, l2lTreeEdges=len(tree)-1,
                countMethod="reconstructed from exposed adaptive tree; M2L parent interactions", **counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("kifmm", "exafmm"), required=True)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--points", type=int, default=100000)
    p.add_argument("--cloud", choices=("inlet", "cube", "sphere"), required=True)
    p.add_argument("--kappa", type=float, required=True)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--ncrit", type=int, default=400)
    args = p.parse_args()
    rng = np.random.default_rng(14)
    if args.cloud == "inlet":
        with np.load(args.mesh) as m:
            grid = api.Grid(m["vertices"], m["elements"], domain_indices=m["domains"])
        points = grid.map_to_point_cloud(8, precision="double")
    elif args.cloud == "cube":
        points = rng.uniform(-1, 1, (args.points,3))
    else:
        points = rng.standard_normal((args.points,3))
        points /= np.linalg.norm(points, axis=1)[:,None]
    n = len(points)
    charges = (rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2*n)
    meta = dict(backend=args.backend, cloud=args.cloud, points=n, kappa=args.kappa,
                order=args.order, ncrit=args.ncrit)
    def report(**row):
        print(json.dumps(dict(meta, **row)), flush=True)
    start = perf_counter()
    if args.backend == "kifmm":
        from bempp_cl.api.fmm.kifmm import _load_kifmm_library
        lib = _load_kifmm_library()
        alloc = lib.helmholtz_fft_f64_alloc
        # Enable the native library's existing pass timings without rebuilding it.
        lib.helmholtz_fft_f64_alloc = lambda timed, *rest: alloc(True, *rest)
        try:
            interface = KifmmInterface(points, points, "helmholtz", args.kappa,
                                       expansion_order=args.order, ncrit=args.ncrit)
        finally:
            lib.helmholtz_fft_f64_alloc = alloc
        interface._evaluate_fmm.restype = ct.POINTER(Times)
        report(stage="setup", seconds=perf_counter()-start)
        report(stage="counts", **kifmm_counts(interface))
        for repeat in range(3):
            interface._clear(interface._fmm)
            interface._attach_charges(interface._fmm, ct.c_void_p(charges.ctypes.data), n)
            start = perf_counter()
            measured = interface._evaluate_fmm(interface._fmm).contents
            elapsed = perf_counter()-start
            times = Counter()
            for i in range(measured.length):
                entry = measured.entries[i]
                times[PASSES[entry.tag]] += entry.milliseconds/1000
            result = interface._copy_result()
            report(stage="passes", repeat=repeat, seconds=elapsed, passSeconds=dict(times))
    else:
        interface = ExafmmInterface(points, points, "helmholtz", args.kappa,
                                    expansion_order=args.order, ncrit=args.ncrit)
        report(stage="setup", seconds=perf_counter()-start)
        report(stage="counts", **exafmm_counts(interface,args.order))
        for repeat in range(3):
            interface._module.update_charges(interface._tree, charges)
            interface._module.clear_values(interface._tree)
            report(stage="pass_start", repeat=repeat)
            start = perf_counter()
            result = interface._module.evaluate(interface._tree, interface._fmm, True)
            report(stage="pass_end", repeat=repeat, seconds=perf_counter()-start)
    indices = np.random.default_rng(2026).choice(n, min(64,n), replace=False)
    truth = []
    for i in indices:
        delta = points[i]-points
        r = np.linalg.norm(delta, axis=1)
        valid = r > 0
        t = charges[valid]*np.exp(1j*args.kappa*r[valid])/(4*np.pi*r[valid])
        grad = (delta[valid]*(t*(1j*args.kappa*r[valid]-1)/r[valid]**2)[:,None]).sum(axis=0)
        truth.append((t.sum(), *grad))
    truth = np.asarray(truth)
    report(stage="accuracy", potentialError=float(np.linalg.norm(result[indices,0]-truth[:,0])/np.linalg.norm(truth[:,0])),
           gradientError=float(np.linalg.norm(result[indices,1:]-truth[:,1:])/np.linalg.norm(truth[:,1:])))


if __name__ == "__main__":
    main()
