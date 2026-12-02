"""Python side of the two-agent simulator (protocol v4.1; the protocol document is in the working repository, not here).

The search itself runs in core.c (compiled on first import). This module:
- builds landscapes with exactly the random draws of sim.make_landscape;
- translates condition names of the protocol (S, S+, G(d0), C(m), V(m), M(m), R(b), VR(b), TP, V(N),
  F-A0, F-A, F-C(m), F-V(m), F-TP) into parameters of the core; X(m), X+(m) (content of an independent
  stranger) and VX(m), VX+(m) (their dose-matched jumps) were added for the control of the note;
- runs one condition on one landscape for a batch of pairs and returns arrays.
"""
import ctypes as ct
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(HERE, "core.so")


def _build():
    src = os.path.join(HERE, "core.c")
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
        subprocess.check_call(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-shared", "-fPIC", "-o", _SO, src])


_build()
_L = ct.CDLL(_SO)

MSG_NONE, MSG_COPY, MSG_OWN, MSG_MAJ, MSG_DOSE, MSG_XCOPY = range(6)
ROLE_HEIGHT, ROLE_COIN = 0, 1
NOUT = 19
OUT_FIELDS = ["evals", "turns", "peaks", "exchanges", "eff_msgs", "dose_sum", "mid_climb", "no_effect",
              "dose_wraps", "rereads", "dist_pos_sum", "dist_best_sum", "same_best", "n_samples",
              "budget_not_reached", "dose_skips", "distinct_points", "best_height", "peaks_within_B"]
TGRID = (1, 5, 10, 25, 50, 100, 200)


class Par(ct.Structure):
    _fields_ = [("N", ct.c_int), ("T", ct.c_int), ("s", ct.c_int), ("comm", ct.c_int), ("msg", ct.c_int),
                ("m", ct.c_int), ("variant", ct.c_int), ("roles", ct.c_int), ("splus", ct.c_int),
                ("gd0", ct.c_int), ("eval_cap", ct.c_long), ("turn_cap", ct.c_long), ("dturns", ct.c_long),
                ("xplus", ct.c_int)]


def make_landscape(n, k, rng):
    """Same random draws and same result as sim.make_landscape, computed in C."""
    tables = rng.random((n, 2 ** (k + 1)))
    pos = np.zeros((n, k + 1), dtype=np.int64)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        pos[i] = np.concatenate(([i], rng.choice(others, size=k, replace=False)))
    F = np.empty(2 ** n, dtype=np.float64)
    _L.gen_F(ct.c_int(n), ct.c_int(k), tables.ctypes.data_as(ct.c_void_p), pos.ctypes.data_as(ct.c_void_p),
             F.ctypes.data_as(ct.c_void_p))
    return F


def spec(name, N):
    """Condition name of the protocol -> dict of core parameters. 'source' names the run whose doses V/VR replay."""
    d = dict(comm=0, msg=MSG_NONE, m=0, variant=0, roles=ROLE_HEIGHT, splus=0, gd0=-1, xplus=0, source=None)
    variant = name.startswith("F-")
    core = name[2:] if variant else name
    if variant:
        d.update(comm=1, variant=1)
    mt = re.fullmatch(r"([A-Z][A-Z0-9]*\+?)(?:\((\d+|N)\))?", core)
    if not mt:
        raise ValueError(name)
    kind, arg = mt.group(1), mt.group(2)
    val = N if arg == "N" else (int(arg) if arg else None)
    if kind == "S" and not variant:
        pass
    elif kind == "S+":
        d.update(splus=1)
    elif kind == "G":
        d.update(gd0=val)
    elif kind == "C":
        d.update(comm=1, msg=MSG_COPY, m=val)
    elif kind == "TP":
        d.update(comm=1, msg=MSG_COPY, m=N)
    elif kind == "M":
        d.update(comm=1, msg=MSG_OWN, m=val)
    elif kind == "R":
        d.update(comm=1, msg=MSG_MAJ, m=val)
    elif kind == "V":
        d.update(comm=1, msg=MSG_DOSE, source=("F-" if variant else "") + ("TP" if val == N else f"C({val})"))
    elif kind == "VR":
        d.update(comm=1, msg=MSG_DOSE, source=f"R({val})")
    elif kind in ("X", "X+") and not variant and val is not None:
        d.update(comm=1, msg=MSG_XCOPY, m=val, xplus=int(kind == "X+"))
    elif kind in ("VX", "VX+") and not variant and val is not None:
        d.update(comm=1, msg=MSG_DOSE, source=f"{kind[1:]}({val})")
    elif kind == "A0" and variant:
        d.update(roles=ROLE_COIN)
    elif kind == "A" and variant:
        pass
    else:
        raise ValueError(name)
    return d


_VIS = {}


def run(F, N, name, T, s, B, base, npairs, th=(), cps=(), dose_in=None, want_dose=False, hist=False,
        d6=False, trace_len=0, turn_cap=None, pair0=0, want_xrec=False):
    """Run condition `name` for `npairs` pairs on landscape F. Budget B (pair evaluations); runs stop at 2B.
    base: 64-bit seed of this landscape (same base => same starts and same streams across conditions).
    pair0: index of the first pair, so that pairs run in separate blocks with the same base are distinct.
    want_xrec: per calendar exchange (source best point, receiver before, after, source ahead, leader), -1 if no effect."""
    sp = spec(name, N)
    if sp["msg"] == MSG_DOSE and dose_in is None:
        raise ValueError(f"{name} needs the doses of {sp['source']}")
    tc = turn_cap if turn_cap is not None else (B if not sp["variant"] else 20 * B)
    P = Par(N=N, T=T, s=s, comm=sp["comm"], msg=sp["msg"], m=sp["m"], variant=sp["variant"], roles=sp["roles"],
            splus=sp["splus"], gd0=sp["gd0"], eval_cap=2 * B, turn_cap=tc, dturns=B // 2, xplus=sp["xplus"])
    th = np.asarray(th, dtype=np.float64)
    cps = np.asarray(cps, dtype=np.int64)
    th_ev = np.empty((npairs, len(th)), dtype=np.int64)
    th_turn = np.empty((npairs, len(th)), dtype=np.int64)
    cp_best = np.empty((npairs, len(cps)), dtype=np.float64)
    nd_max = tc // T + 2
    dose_out = np.zeros((npairs, nd_max), dtype=np.int32) if (want_dose or sp["msg"] == MSG_DOSE) else None
    nd_out = np.zeros(npairs, dtype=np.int32) if dose_out is not None else None
    if dose_in is not None:
        din, nd_in = dose_in
        di = np.zeros((npairs, nd_max), dtype=np.int32)
        w = min(din.shape[1], nd_max)
        di[:, :w] = din[:, :w]
        nd_in = np.minimum(np.asarray(nd_in, dtype=np.int32), nd_max).astype(np.int32)
    else:
        di = nd_in = None
    H = np.zeros(4096, dtype=np.int64) if hist else None
    pm_sum = np.zeros((N + 1, len(TGRID))) if d6 else None
    pm_cnt = np.zeros((N + 1, len(TGRID)), dtype=np.int64) if d6 else None
    if N not in _VIS:
        _VIS[N] = np.zeros(max(1, (1 << N) // 8), dtype=np.uint8)
    touched = np.empty(2 * B + 64, dtype=np.int32)
    out = np.empty((npairs, NOUT))
    xrec = np.full((npairs, nd_max, 5), -2, dtype=np.int64) if want_xrec else None
    if trace_len:
        assert npairs == 1
        trace = np.full((trace_len, 2, 2, 6), np.nan)
        xinfo = np.full((tc + 2, 2), -9, dtype=np.int32)
    else:
        trace = xinfo = None
    vp = lambda a: a.ctypes.data_as(ct.c_void_p) if a is not None else None  # noqa: E731
    _L.run_batch(vp(F), ct.byref(P), ct.c_uint64(base), ct.c_int(pair0), ct.c_int(npairs),
                 ct.c_int(len(th)), vp(th), vp(th_ev), vp(th_turn),
                 ct.c_int(len(cps)), vp(cps), vp(cp_best),
                 vp(di), vp(nd_in), vp(dose_out), vp(nd_out), ct.c_int(nd_max),
                 vp(H), ct.c_int(4096 if hist else 0), vp(pm_sum), vp(pm_cnt),
                 vp(_VIS[N]), vp(touched), vp(out), vp(trace), ct.c_long(trace_len), vp(xinfo), vp(xrec))
    res = dict(th_ev=th_ev, th_turn=th_turn, cp_best=cp_best, out=out,
               **{f: out[:, i] for i, f in enumerate(OUT_FIELDS)})
    if dose_out is not None:
        res["dose"] = (dose_out, nd_out)
    if hist:
        res["hist"] = H
    if d6:
        res["pm_sum"], res["pm_cnt"] = pm_sum, pm_cnt
    if trace_len:
        res["trace"], res["xinfo"] = trace, xinfo
    if want_xrec:
        res["xrec"] = xrec
    return res


_L.t_climb.restype = ct.c_uint32
_L.t_flip.restype = ct.c_uint32
_L.t_majority.restype = ct.c_uint32


def t_climb(F, N, x, seed):
    return int(_L.t_climb(F.ctypes.data_as(ct.c_void_p), ct.c_int(N), ct.c_uint32(x), ct.c_uint64(seed)))


def t_flip(N, x, d, seed):
    return int(_L.t_flip(ct.c_int(N), ct.c_uint32(x), ct.c_int(d), ct.c_uint64(seed)))


def t_stranger(F, N, s, base, q, nt):
    """best point of the stranger of pair q at the end of each turn 1..nt (the stranger alone)"""
    bx = np.empty(nt, dtype=np.int64)
    _L.t_stranger(F.ctypes.data_as(ct.c_void_p), ct.c_int(N), ct.c_int(s), ct.c_uint64(base), ct.c_int(q),
                  ct.c_long(nt), bx.ctypes.data_as(ct.c_void_p))
    return bx


def t_majority(N, x, src, b, seed):
    d = ct.c_int32(0)
    y = int(_L.t_majority(ct.c_int(N), ct.c_uint32(x), ct.c_uint32(src), ct.c_int(b), ct.c_uint64(seed), ct.byref(d)))
    return y, d.value


if __name__ == "__main__":
    sys.exit("import this module; tests are in test_core.py")
