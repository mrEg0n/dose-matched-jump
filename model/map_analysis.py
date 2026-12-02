"""Phase 1 analysis (protocol v4.1, sec. 5 and 7): everything here is an OBSERVATION of the map.

Reads results/nk_map/cell_*.npz and writes results/map_analysis/:
  conditions.csv   every condition of every cell: success within B/2, B, 2B (mean over landscapes of the per-landscape
                   share of pairs, 95% bootstrap CI clustered on landscapes), restricted mean time to the summit and
                   to the global maximum, real dose per message, rereads, mid-climb share, peaks within B, distances
  differences.csv  paired differences (C−V, C−M, C−S+, TP−V(N), R−VR, variant contrasts) with clustered bootstrap CI
  curves.csv       every curve (in m at fixed T, in T at fixed m, in s): best value, bootstrap frequency of each value
                   as best, set within delta (values whose difference from the best has CI lower bound > −delta)
  summary.txt      calibration summary and the m x T tables of success within B, per cell
Bootstrap: 10 000 resamples of landscapes, the same resamples for every quantity of a cell (paired).
"""
import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.path.join(HERE, "results", "nk_map")
OUT = os.path.join(HERE, "results", "map_analysis")
DELTA, NB = 0.05, 10000


class Cell:
    def __init__(self, path):
        z = np.load(path)
        self.z = z
        self.B, self.L = int(z["B"]), int(z["L"])
        self.nl = z["thev"].shape[0]
        self.keys = list(zip(z["cond_block"].tolist(), z["cond_name"].tolist(), z["cond_T"].tolist(), z["cond_s"].tolist()))
        self.idx = {k: i for i, k in enumerate(self.keys)}
        self.f = {f: j for j, f in enumerate(z["out_fields"].tolist())}
        self.N = int(z["pm"].shape[2]) - 1
        self.K = int(os.path.basename(path).split("_K")[1].split(".")[0])
        self.thev, self.thturn, self.outp = z["thev"], z["thturn"], z["outp"]
        self.single = z["single"]
        self.primary_time = self.single.mean() > 0.5          # sec. 6: more than half single-summit landscapes
        rng = np.random.default_rng([self.N, self.K, 7])
        self.bidx = rng.integers(0, self.nl, (NB, self.nl))

    def key(self, block, name, T=50, s=3):
        if name in ("S", "S+") or name.startswith("G("):
            block, T = ("base", 50) if s == 3 else ("B3", T)
        return self.idx.get((block, name, T, s))

    # per-landscape quantities (vectors of length nl)
    def success(self, i, budget, which=0):
        e = self.thev[:, i, :, which]
        return ((e > 0) & (e <= budget)).mean(1)

    def rmst(self, i, which=0):
        """restricted mean time in turns, horizon = the turn at which the pair reached 2B evaluations"""
        hor = self.outp[:, i, :, self.f["turns"]]
        e, t = self.thev[:, i, :, which], self.thturn[:, i, :, which]
        hit = (e > 0) & (e <= 2 * self.B)
        return np.where(hit, np.minimum(t, hor), hor).mean(1)

    def rmst_eval(self, i, which=0):
        """restricted mean effort in pair evaluations, horizon 2B (sec. 5: needed for the variant B6)"""
        e = self.thev[:, i, :, which]
        hit = (e > 0) & (e <= 2 * self.B)
        return np.where(hit, e, 2 * self.B).mean(1)

    def field(self, i, name):
        return self.outp[:, i, :, self.f[name]].mean(1)

    def ratio(self, i, num, den):
        n, d = self.outp[:, i, :, self.f[num]].sum(1), self.outp[:, i, :, self.f[den]].sum(1)
        return np.where(d > 0, n / np.maximum(d, 1), np.nan)

    def primary(self, i):
        """primary measure: success within B; in single-summit cells, minus the restricted time to the global max
        (sign flipped so that larger is better, in units of the horizon)"""
        if self.primary_time:
            return -self.rmst(i, which=1) / self.B
        return self.success(i, self.B)

    def boot(self, v):
        v = np.asarray(v, float)
        b = np.nanmean(v[self.bidx], axis=1)
        return float(np.nanmean(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    def curve(self, labels, vecs):
        """best value, bootstrap frequency of each label as best, set within delta"""
        M = np.array(vecs)                                   # (n_values, nl)
        means = np.nanmean(M, axis=1)
        best = int(np.argmax(means))
        bs = np.nanmean(M[:, self.bidx], axis=2)             # (n_values, NB)
        freq = np.bincount(np.argmax(bs, axis=0), minlength=len(labels)) / NB
        within = []
        for j in range(len(labels)):
            d = M[j] - M[best]
            lo = np.percentile(np.nanmean(d[self.bidx], axis=1), 2.5)
            if j == best or lo > -DELTA:
                within.append(labels[j])
        return labels[best], means, freq, within


def m_axis(c, block, T):
    """m-curve at fixed T: S (m=0), C(m) for m<N, TP (m=N); same for V and M"""
    ms = sorted({int(n[2:-1]) for (b, n, t, s) in c.keys if b == block and t == T and n.startswith("C(")})
    labels = [0] + ms + [c.N]
    C = [c.key("base", "S")] + [c.key(block, f"C({m})", T) for m in ms] + [c.key(block, "TP", T)]
    V = [None] + [c.key(block, f"V({m})", T) for m in ms] + [c.key(block, "V(N)", T)]
    Mm = [None] + [c.key(block, f"M({m})", T) for m in ms] + [c.key(block, "M(N)", T)]
    return labels, C, V, Mm


def t_values(c, block):
    return sorted({t for (b, n, t, s) in c.keys if b == block and n == "TP"})


def main():
    os.makedirs(OUT, exist_ok=True)
    cells = [Cell(p) for p in sorted(glob.glob(os.path.join(IN, "cell_N*_K*.npz")))]
    rows, drows, crows, txt = [], [], [], []
    for c in cells:
        tag = f"N={c.N} K={c.K}"
        z = c.z
        txt.append(f"\n=== {tag}  B={c.B}  L={c.L}  B/L={c.B / c.L:.0f}  landscapes={c.nl}")
        txt.append(f"calibration: single summit in {c.single.mean():.0%} of landscapes -> primary measure "
                   f"{'TIME to the global maximum' if c.primary_time else 'success within B'}; "
                   f"share of S above h* in calibration: median {np.median(z['p_cal']):.2f} "
                   f"(min {z['p_cal'].min():.2f}, max {z['p_cal'].max():.2f}); points at the summit: median "
                   f"{np.median(z['npoints']):.0f}; h* median {np.median(z['h']):.4f}")
        # 1. every condition
        for i, (b, n, T, s) in enumerate(c.keys):
            r = dict(cell=tag, block=b, cond=n, T=T, s=s, T_in_climbs=round(T / c.L, 3))
            for lab, bud in (("succ_B/2", c.B // 2), ("succ_B", c.B), ("succ_2B", 2 * c.B)):
                m, lo, hi = c.boot(c.success(i, bud))
                r[lab], r[lab + "_lo"], r[lab + "_hi"] = round(m, 4), round(lo, 4), round(hi, 4)
            for lab, w in (("rmst_summit", 0), ("rmst_globalmax", 1)):
                m, lo, hi = c.boot(c.rmst(i, w))
                r[lab], r[lab + "_lo"], r[lab + "_hi"] = round(m, 1), round(lo, 1), round(hi, 1)
            r["dose_per_msg"] = round(float(np.nanmean(c.ratio(i, "dose_sum", "eff_msgs"))), 3)
            r["msg_eff_per_exchange"] = round(float(np.nanmean(c.ratio(i, "eff_msgs", "exchanges"))), 3)
            r["mid_climb_share"] = round(float(np.nanmean(c.ratio(i, "mid_climb", "eff_msgs"))), 3)
            r["reread_share"] = round(float(np.nanmean(c.ratio(i, "rereads", "evals"))), 3)
            r["peaks_within_B"] = round(float(c.field(i, "peaks_within_B").mean()), 1)
            ns = c.outp[:, i, :, c.f["n_samples"]].sum()
            r["dist_pos"] = round(float(c.outp[:, i, :, c.f["dist_pos_sum"]].sum() / max(ns, 1)), 4)
            r["dist_best"] = round(float(c.outp[:, i, :, c.f["dist_best_sum"]].sum() / max(ns, 1)), 4)
            r["same_best_share"] = round(float(c.outp[:, i, :, c.f["same_best"]].sum() / max(ns, 1)), 4)
            r["dose_wraps"] = float(c.outp[:, i, :, c.f["dose_wraps"]].sum())
            r["dose_skips"] = float(c.outp[:, i, :, c.f["dose_skips"]].sum())
            rows.append(r)

        def diff(label, i, j, block, T, s=3):
            if i is None or j is None:
                return
            ms = [("primary", c.primary), ("succ_B", lambda k: c.success(k, c.B))]
            if block == "B6":     # in the variant time in turns is partly fixed by the rules: effort in evaluations too
                w = 1 if c.primary_time else 0
                ms.append(("effort_evaluations", lambda k: -c.rmst_eval(k, w) / (2 * c.B)))
            for meas, fn in ms:
                m, lo, hi = c.boot(fn(i) - fn(j))
                inside = lo > -DELTA and hi < DELTA            # delta = 5 points, or 5% of the horizon for time
                outcome = ("above" if lo > 0 else "below" if hi < 0 else "equivalent" if inside else "undetermined")
                if outcome in ("above", "below") and inside:
                    outcome += ", within the margin"
                drows.append(dict(cell=tag, block=block, T=T, s=s, contrast=label, measure=meas,
                                  diff=round(m, 4), lo=round(lo, 4), hi=round(hi, 4), outcome=outcome))

        # 2. m x T blocks
        for block in ("B1", "B5"):
            Ts = t_values(c, block)
            if not Ts:
                continue
            txt.append(f"[{block}] success within B ({'primary measure: time' if c.primary_time else 'primary measure'}); "
                       f"rows T (in turns, in brackets in climbs), columns m (0 = S, {c.N} = TP)")
            labels0 = None
            for T in Ts:
                labels, C, V, Mm = m_axis(c, block, T)
                labels0 = labels
                vals = [c.success(i, c.B).mean() for i in C]
                txt.append(f"  T={T:<4}({T / c.L:4.2f}) " + " ".join(f"{v:5.2f}" for v in vals))
                for kind, lst in (("C", C), ("V", [C[0]] + V[1:]), ("M", [C[0]] + Mm[1:])):
                    if any(i is None for i in lst):
                        continue
                    best, means, freq, within = c.curve(labels, [c.primary(i) for i in lst])
                    crows.append(dict(cell=tag, block=block, curve=f"{kind}(m) at T={T}", best=best,
                                      values=" ".join(map(str, labels)), means=" ".join(f"{v:.4f}" for v in means),
                                      freq_best=" ".join(f"{v:.2f}" for v in freq), within_delta=" ".join(map(str, within))))
                for k, m in enumerate(labels[1:], start=1):
                    diff(f"C({m})-S" if m < c.N else "TP-S", C[k], C[0], block, T)
                    diff(f"C({m})-V({m})" if m < c.N else "TP-V(N)", C[k], V[k], block, T)
                    diff(f"C({m})-M({m})" if m < c.N else "TP-M(N)", C[k], Mm[k], block, T)
                    diff(f"C({m})-S+" if m < c.N else "TP-S+", C[k], c.key("base", "S+"), block, T)
            txt.append("               m: " + " ".join(f"{m:5d}" for m in labels0))
            for m in labels0[1:]:
                for kind, nm in (("C", f"C({m})" if m < c.N else "TP"), ("V", f"V({m})" if m < c.N else "V(N)")):
                    lst = [c.key(block, nm, T) for T in Ts]
                    if any(i is None for i in lst):
                        continue
                    best, means, freq, within = c.curve(Ts, [c.primary(i) for i in lst])
                    crows.append(dict(cell=tag, block=block, curve=f"{nm} in T", best=best,
                                      values=" ".join(map(str, Ts)), means=" ".join(f"{v:.4f}" for v in means),
                                      freq_best=" ".join(f"{v:.2f}" for v in freq), within_delta=" ".join(map(str, within))))
        # 3. B2 summaries
        for b in sorted({int(n[2:-1]) for (bl, n, t, s) in c.keys if bl == "B2" and n.startswith("R(")}):
            diff(f"R({b})-VR({b})", c.key("B2", f"R({b})"), c.key("B2", f"VR({b})"), "B2", 50)
        # 4. B3 curves in s
        if any(k[0] == "B3" for k in c.keys):
            ss = [1, 2, 3, 4, 6, 8]
            for nm in ("S", "C(3)", "V(3)"):
                lst = [(c.key("base", nm) if nm == "S" else c.key("B1", nm, 50)) if s == 3 else c.idx.get(("B3", nm, 50, s))
                       for s in ss]
                if any(i is None for i in lst):
                    continue
                best, means, freq, within = c.curve(ss, [c.primary(i) for i in lst])
                crows.append(dict(cell=tag, block="B3", curve=f"{nm} in s", best=best, values=" ".join(map(str, ss)),
                                  means=" ".join(f"{v:.4f}" for v in means), freq_best=" ".join(f"{v:.2f}" for v in freq),
                                  within_delta=" ".join(map(str, within))))
        # 5. B6 variant contrasts (success within B; time in turns and evaluations differ here, see conditions.csv)
        if any(k[0] == "B6" for k in c.keys):
            diff("F-C(3)-C(3)", c.key("B6", "F-C(3)"), c.key("B1", "C(3)", 50), "B6", 50)
            diff("F-TP-TP", c.key("B6", "F-TP"), c.key("B1", "TP", 50), "B6", 50)
            diff("F-A-F-A0", c.key("B6", "F-A"), c.key("B6", "F-A0"), "B6", 50)
            diff("F-A0-S", c.key("B6", "F-A0"), c.key("base", "S"), "B6", 50)
            diff("F-C(3)-F-V(3)", c.key("B6", "F-C(3)"), c.key("B6", "F-V(3)"), "B6", 50)
        # 6. D6: distance t turns after a message vs twins G(d0) at the nearest d0, summed over landscapes
        pm = z["pm"].sum(0)                                   # (ncond, N+1, nT, 2)
        g = {}
        for d0 in range(c.N + 1):
            i = c.key("base", f"G({d0})")
            if i is not None:
                g[d0] = pm[i, d0]                             # (nT, 2)
        txt.append("[D6] mean distance between the positions t turns after a message, minus that of the twins started at the "
                   "nearest distance (t = " + " ".join(map(str, z["tgrid"])) + "), T=50, B1 or B5. Approximation: "
                   "twins exist only for d0 = 0,1,2,3,4,6,8,11; at equal distance the lower d0 is used, above 11 we use 11")
        blk = "B1" if any(k[0] == "B1" for k in c.keys) else "B5"
        T50 = 50 if blk == "B1" else min(t_values(c, blk), key=lambda t: abs(t / c.L - 1))
        for nm in ["C(1)", "C(3)", "C(8)", "TP"]:
            i = c.key(blk, nm, T50)
            if i is None:
                continue
            s_, n_ = pm[i, :, :, 0], pm[i, :, :, 1]
            line = []
            for j, t in enumerate(z["tgrid"]):
                if n_[:, j].sum() == 0:
                    line.append("   -  "); continue
                d_msg = s_[:, j].sum() / n_[:, j].sum()
                gref = sum(n_[d0, j] * (g[min(g, key=lambda x: abs(x - d0))][j, 0] /
                                        max(g[min(g, key=lambda x: abs(x - d0))][j, 1], 1))
                           for d0 in range(c.N + 1) if n_[d0, j] > 0) / n_[:, j].sum()
                line.append(f"{d_msg - gref:+6.2f}")
            txt.append(f"  {nm:6s} (T={T50}) " + " ".join(line))
    for name, data in (("conditions.csv", rows), ("differences.csv", drows), ("curves.csv", crows)):
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader(); w.writerows(data)
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
