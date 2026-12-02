"""Automated tests required by the protocol v4.1, sec. 12.1. Run: python3 test_core.py
Each test prints PASS or raises AssertionError."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nk  # noqa: E402
from sim import make_landscape as sim_make, is_local_optimum  # noqa: E402

N, K, B = 14, 5, 600
F = nk.make_landscape(N, K, np.random.default_rng(7001))
pc = lambda v: bin(int(v)).count("1")  # noqa: E731
MAIN = ["S", "S+", "C(1)", "C(3)", "C(8)", "TP", "M(3)", "M(N)", "R(1)", "R(4)", "R(N)"]


def ok(name):
    print("PASS", name)


def trace(name, base, T=20, dose_in=None, BB=B):
    return nk.run(F, N, name, T, 3, BB, base, 1, th=[2.0], trace_len=6 * BB, dose_in=dose_in,
                  want_dose=True)


def t_landscape():
    for n, k, sd in ((10, 3, 1), (12, 0, 2), (13, 12, 3), (16, 6, 4)):
        a = sim_make(n, k, np.random.default_rng(sd))
        b = nk.make_landscape(n, k, np.random.default_rng(sd))
        assert np.allclose(a, b, rtol=0, atol=1e-12), (n, k)
        assert a.min() == 0 and abs(b.max() - 1) < 1e-15
    ok("landscape identical to sim.make_landscape")


def t_peak():
    rng = np.random.default_rng(1)
    for i in range(300):
        p = nk.t_climb(F, N, int(rng.integers(1 << N)), i)
        assert is_local_optimum(F, p, N), i
    ok("the detected peak is a local maximum (300 climbs)")


def t_flip():
    rng = np.random.default_rng(2)
    for d in range(0, 9):
        for i in range(200):
            x = int(rng.integers(1 << 22))
            assert pc(x ^ nk.t_flip(22, x, d, 1000 * d + i)) == d
    ok("a kick flips exactly s distinct variables")


def t_two_per_turn():
    for nm in MAIN + ["G(0)", "G(4)"]:
        r = nk.run(F, N, nm, 20, 3, B, 11, 10)
        assert np.all(r["evals"] == 2 * r["turns"]) and np.all(r["turns"] == B), nm
        assert np.all(r["evals"] == r["rereads"] + r["distinct_points"]), nm
    assert nk._VIS[N].sum() == 0
    ok("main design: 2 evaluations per turn, B turns; counter = actual reads; working memory reset")


def end_states(tr, i):
    """end-of-turn snapshots of agent i: rows t=1.. (x, bx, h, bh, pend, stopped)"""
    return tr[1:, 1, i, :]


def t_memory():
    for nm in MAIN:
        for base in range(5):
            r = trace(nm, 100 + base)
            tr = r["trace"]; T_ = int(r["turns"][0])
            for i in (0, 1):
                e = end_states(tr, i)[:T_ - 1]
                occ = np.where(e[:, 4] == 0, F[e[:, 0].astype(np.int64)], -1.0)
                run_max = np.maximum.accumulate(occ)
                assert np.allclose(e[:, 3], run_max), (nm, base, i)
                assert np.allclose(F[e[:, 1].astype(np.int64)], e[:, 3]), (nm, base, i)
    ok("the best point is always the highest point occupied")


def exchange_turns(r, T):
    return [t for t in range(T, int(r["turns"][0]) + 1, T) if t < r["trace"].shape[0]]


def t_messages():
    T = 20
    for nm in ["C(1)", "C(3)", "C(8)", "TP", "M(3)", "R(1)", "R(4)", "R(N)"]:
        m = {"TP": N, "R(N)": N}.get(nm, int(nm[2:-1]) if nm[0] in "CM" else None)
        neff = 0
        for base in range(6):
            r = trace(nm, 200 + base, T=T)
            tr, xi = r["trace"], r["xinfo"]
            for t in exchange_turns(r, T):
                prev, now = tr[t - 1, 1], tr[t, 0]
                lead, d = xi[t]
                if prev[0, 1] == prev[1, 1]:
                    assert lead == -1 and np.array_equal(prev[:, :2], now[:, :2]), (nm, t)
                    continue
                exp_lead = 0 if prev[0, 3] > prev[1, 3] else 1 if prev[1, 3] > prev[0, 3] else lead
                assert lead == exp_lead, (nm, t)
                A, Bf = int(lead), 1 - int(lead)
                assert now[A, 0] == prev[A, 0] and now[A, 1] == prev[A, 1], (nm, t, "leader changed")
                xb, xa = int(prev[Bf, 0]), int(now[Bf, 0])
                ch = xb ^ xa
                assert pc(ch) == d, (nm, t)
                src = int(prev[Bf, 1]) if nm.startswith("M") else int(prev[A, 1])
                if not nm.startswith("R"):   # R sets axes to the group value, not to the leader's bit
                    assert ch & ~(xb ^ src) == 0, (nm, t, "changed an axis that already agreed")
                    assert (xa ^ src) & ch == 0, (nm, t, "changed axis not set to source")
                if nm[0] in "CM" and nm != "TP":
                    assert d <= m
                if nm in ("TP", "R(N)"):
                    assert xa == src
                if d > 0:
                    assert now[Bf, 4] == 1
                    neff += 1
        assert neff > 10, (nm, neff)
    ok("messages change only the agent behind, only the variables sent, toward the right source; "
       "coinciding best points = no effect; TP lands on the best point of the agent ahead; M copies only from its own")


def t_crn():
    T = 20
    for nm in ["C(3)", "TP", "M(3)", "R(4)"]:
        for base in range(5):
            a = trace(nm, 300 + base, T=T)
            s = trace("S", 300 + base, T=T)
            xi = a["xinfo"]
            for i in (0, 1):
                first = None
                for t in exchange_turns(a, T):
                    lead, d = xi[t]
                    if lead >= 0 and lead != i and d > 0:
                        first = t
                        break
                if first is None:
                    first = int(a["turns"][0]) + 1
                ea, es = end_states(a["trace"], i), end_states(s["trace"], i)
                k = first - 1  # end-of-turn rows 1..first-1 must match
                assert np.array_equal(ea[:k, :2], es[:k, :2]), (nm, base, i, first)
    ok("until it receives a message, an agent follows the same trajectory as in S")


def t_dose():
    T = 20
    for src_nm, v_nm in (("C(3)", "V(3)"), ("C(8)", "V(8)"), ("R(4)", "VR(4)"), ("TP", "V(N)")):
        for base in range(5):
            c = trace(src_nm, 400 + base, T=T)
            v = trace(v_nm, 400 + base, T=T, dose_in=c["dose"])
            dc, ndc = c["dose"]
            for t in exchange_turns(v, T):
                k = t // T - 1
                lead, d = v["xinfo"][t]
                if lead >= 0:
                    assert d == dc[0, k], (v_nm, base, t)
                    prev, now = v["trace"][t - 1, 1], v["trace"][t, 0]
                    Bf = 1 - lead
                    assert pc(int(prev[Bf, 0]) ^ int(now[Bf, 0])) == d
    ok("V and VR replay the dose series of C, R and TP by scheduled-exchange index")


def t_majority():
    rng = np.random.default_rng(5)
    for i in range(2000):
        n = int(rng.integers(2, 23))
        b = int(rng.integers(1, n + 1))
        x, src = int(rng.integers(1 << n)), int(rng.integers(1 << n))
        y, d = nk.t_majority(n, x, src, b, i)
        assert pc(x ^ y) == d
        z, d0 = nk.t_majority(n, src, src, b, i)
        assert z == src and d0 == 0
        if b == n:
            assert y == src
        if b == 1:
            ones = pc(src)
            if 2 * ones != n:
                v = 1 if 2 * ones > n else 0
                have = pc(x) if v else n - pc(x)
                need = (n + 1) // 2
                assert d == max(0, need - have)
                assert (pc(y) if v else n - pc(y)) >= need
    a = nk.run(F, N, "R(N)", 20, 3, B, 77, 10, th=[0.95, 1.0])
    t = nk.run(F, N, "TP", 20, 3, B, 77, 10, th=[0.95, 1.0])
    assert np.array_equal(a["out"], t["out"]) and np.array_equal(a["th_ev"], t["th_ev"])
    ok("R does not move an identical receiver; it changes the minimum needed; R(N) coincides with TP")


def t_variant():
    T = 20
    for nm in ["C(3)", "TP", "V(3)"]:
        for base in range(5):
            src = None
            if nm == "V(3)":
                src = trace("C(3)", 500 + base, T=T)["dose"]
                fsrc = trace("F-C(3)", 500 + base, T=T)["dose"]
            a = trace(nm, 500 + base, T=T, dose_in=src)
            f = trace("F-" + nm, 500 + base, T=T, dose_in=fsrc if nm == "V(3)" else None)
            tf = f["trace"]
            stop_rows = np.where(tf[1:, 1, :, 5].max(axis=1) == 1)[0]
            first_stop = int(stop_rows[0]) + 1 if len(stop_rows) else int(f["turns"][0])
            ea, ef = a["trace"][1:first_stop, 1], tf[1:first_stop, 1]
            assert np.array_equal(ea[:, :, :2], ef[:, :, :2]), (nm, base, first_stop)
            assert first_stop < int(f["turns"][0]) - 1
    ok("variant: identical to the main design until the agent ahead first stops")


def t_k0():
    n = 12
    F0 = nk.make_landscape(n, 0, np.random.default_rng(9))
    rng = np.random.default_rng(3)
    for i in range(100):
        assert F0[nk.t_climb(F0, n, int(rng.integers(1 << n)), i)] == 1.0
    r = nk.run(F0, n, "S", 20, 3, 400, 1, 20, th=[1.0])
    assert np.all(r["th_ev"][:, 0] > 0)
    ok("with K = 0 every climb reaches the global maximum")


def t_seeds():
    for nm in ["S", "C(3)", "F-C(3)", "G(3)"]:
        a = nk.run(F, N, nm, 20, 3, B, 9, 8, th=[0.9, 1.0], cps=[300, 600])
        b = nk.run(F, N, nm, 20, 3, B, 9, 8, th=[0.9, 1.0], cps=[300, 600])
        assert all(np.array_equal(a[k], b[k]) for k in ("out", "th_ev", "cp_best"))
    c = nk.run(F, N, "S", 20, 3, B, 10, 8, th=[0.9])
    assert not np.array_equal(a["out"], c["out"])
    ok("same seeds, same results; different seeds, different results")


def t_twins():
    for d0 in (0, 1, 4, 11):
        r = trace(f"G({d0})", 600 + d0)
        tr = r["trace"]
        assert pc(int(tr[1, 0, 0, 0]) ^ int(tr[1, 0, 1, 0])) == d0
    ok("G(d0) starts with the two agents d0 variables apart")


def t_first_turn():
    for nm in ["C(3)", "TP", "M(3)", "R(4)", "F-C(3)", "F-A0"]:
        for base in range(5):
            r = trace(nm, 700 + base, T=1)
            assert r["xinfo"][1, 0] == -1 and r["xinfo"][1, 1] == 0, (nm, base)
    ok("with T = 1 the first exchange, before any evaluation, has no effect")


def t_variant_stop():
    T = 20
    for nm in ["F-A0", "F-A", "F-C(3)", "F-TP"]:
        nstop = 0
        for base in range(6):
            r = trace(nm, 800 + base, T=T)
            tr = r["trace"]; T_ = min(int(r["turns"][0]), tr.shape[0] - 1)
            for t in range(1, T_):
                e0, e1 = tr[t, 1], tr[t + 1, 1]
                assert not (e1[0, 5] == 1 and e1[1, 5] == 1), (nm, t, "both stopped")
                for i in (0, 1):
                    if e1[i, 5] == 1:
                        nstop += 1
                        assert is_local_optimum(F, int(e1[i, 0]), N)
                    if e0[i, 5] == 1 and e1[i, 5] == 1:
                        assert e0[i, 0] == e1[i, 0], (nm, t, "stopped agent moved")
                    if e0[i, 5] == 1 and e1[i, 5] == 0:
                        assert (t + 1) % T == 0, (nm, t, "restart outside an exchange")
        assert nstop > 100, (nm, nstop)
    ok("variant: a stopped agent sits on a local maximum and does not move; it restarts only at an exchange; never both stopped")


def t_splus():
    for base in range(5):
        r = trace("S+", 900 + base)
        tr = r["trace"]; T_ = int(r["turns"][0])
        for i in (0, 1):
            e = tr[1:T_, 1, i]
            # after every landing evaluation (pend 1 -> 0) the agent is within s axes of its best
            for t in range(1, len(e)):
                if e[t - 1, 4] == 1 and e[t, 4] == 0:
                    assert pc(int(e[t, 0]) ^ int(e[t - 1, 1])) == 3, (base, i, t)
    ok("S+: the kick starts from the best point")


def t_measures():
    r = nk.run(F, N, "S", 20, 3, B, 31, 20, th=[0.8, 0.9, 0.95, 1.0], cps=[B // 2, B, 2 * B], hist=True)
    te, cb = r["th_ev"], r["cp_best"]
    for row in te:
        hit = row[row > 0]
        assert np.all(np.diff(hit) >= 0)
    assert np.all(np.diff(cb, axis=1) >= 0) and np.allclose(cb[:, -1], r["best_height"])
    assert np.all((te[:, 1] < 0) | (te[:, 1] > B) | (cb[:, 1] >= 0.9 - 1e-12))
    assert r["hist"].sum() == r["peaks"].sum() - 2 * 20
    assert np.all(r["peaks_within_B"] <= r["peaks"]) and np.all(r["budget_not_reached"] == 0)
    ok("thresholds and checkpoints consistent; L counts only the stretches between two kicks; peaks within B")


def trace_x(name, base, T=20, dose_in=None):
    return nk.run(F, N, name, T, 3, B, base, 1, th=[2.0], trace_len=6 * B, dose_in=dose_in,
                  want_dose=True, want_xrec=True)


def t_stranger():
    T = 20
    for nm in ["X(1)", "X(3)", "X(8)", "X+(3)", "X+(8)", "X(N)"]:
        m = N if nm.endswith("(N)") else int(nm[nm.index("(") + 1:-1])
        plus = nm.startswith("X+")
        neff = nskip = 0
        for base in range(6):
            r = trace_x(nm, 600 + base, T=T)
            assert np.all(r["evals"] == 2 * r["turns"]), (nm, "the stranger must not use the pair's budget")
            tr, xi, xr = r["trace"], r["xinfo"], r["xrec"][0]
            xs = nk.t_stranger(F, N, 3, 600 + base, 0, int(r["turns"][0]))   # the stranger alone
            for t in exchange_turns(r, T):
                k = t // T - 1
                prev, now = tr[t - 1, 1], tr[t, 0]
                lead, d = xi[t]
                if prev[0, 1] == prev[1, 1]:
                    assert lead == -1 and np.all(xr[k] == -1), (nm, t)
                    continue
                exp_lead = 0 if prev[0, 3] > prev[1, 3] else 1 if prev[1, 3] > prev[0, 3] else lead
                assert lead == exp_lead and xr[k, 4] == lead, (nm, t)
                A, Bf = int(lead), 1 - int(lead)
                assert now[A, 0] == prev[A, 0] and now[A, 1] == prev[A, 1], (nm, t, "leader changed")
                src = int(xr[k, 0])
                assert src == xs[t - 2], (nm, t, "source is not the stranger's best point")
                assert xr[k, 3] == int(F[src] > prev[Bf, 3]), (nm, t)
                xb, xa = int(prev[Bf, 0]), int(now[Bf, 0])
                assert xr[k, 1] == xb and xr[k, 2] == xa
                ch = xb ^ xa
                assert pc(ch) == d and d <= m, (nm, t)
                assert ch & ~(xb ^ src) == 0 and (xa ^ src) & ch == 0, (nm, t, "changed axis not set to the stranger")
                if plus and not xr[k, 3]:
                    assert d == 0, (nm, t, "X+ copied from a stranger that is not ahead")
                    nskip += 1
                if m == N and (not plus or xr[k, 3]):
                    assert xa == src
                neff += d > 0
        assert neff > 10, (nm, neff)
        assert (nskip > 0) == plus, (nm, nskip)
    ok("X and X+: the source is the stranger's best point (computed alone, without the pair), never the "
       "partner; roles and ties as in C; X+ copies only if the stranger is ahead; the stranger does not use the budget")


def t_dose_x():
    T = 20
    for src_nm, v_nm in (("X(3)", "VX(3)"), ("X(8)", "VX(8)"), ("X+(3)", "VX+(3)"), ("X(N)", "VX(N)")):
        n = 0
        for base in range(5):
            c = trace_x(src_nm, 700 + base, T=T)
            v = trace_x(v_nm, 700 + base, T=T, dose_in=c["dose"])
            dc, ndc = c["dose"]
            for t in exchange_turns(v, T):
                k = t // T - 1
                lead, d = v["xinfo"][t]
                if lead >= 0:
                    assert d == dc[0, k], (v_nm, base, t)
                    prev, now = v["trace"][t - 1, 1], v["trace"][t, 0]
                    assert pc(int(prev[1 - lead, 0]) ^ int(now[1 - lead, 0])) == d
                    assert v["xrec"][0, k, 0] == -1, (v_nm, t, "VX reads no source")
                    n += 1
        assert n > 20
    ok("VX and VX+ replay the dose series of X and X+ by scheduled-exchange index, without reading any source")


if __name__ == "__main__":
    for f in (t_landscape, t_peak, t_flip, t_two_per_turn, t_memory, t_messages, t_crn, t_dose, t_majority,
              t_variant, t_k0, t_seeds, t_twins, t_first_turn, t_variant_stop, t_splus, t_measures,
              t_stranger, t_dose_x):
        f()
    print("TUTTI I TEST PASSATI")
