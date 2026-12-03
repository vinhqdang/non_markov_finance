"""Experiment 14 -- asynchronous sampling: the staleness attenuation factor eta.

Asset i observes a common Brownian factor only at its own last-trade times.  With
clock S_j = X_j + a Z (alpha-stable, shared Z), the common factor is seen over the
clock intervals I_j = (H_j(t), H_j(T)], and the attenuation of covariance over
[t, t+Delta] is

    eta(t, Delta) = E|I_1 cap I_2| / (alpha Delta),

which by self-similarity depends only on x = Delta/t.  Four claims are tested.

 1. Formula check (alpha = 1/2): the joint cdf G(s) = P[H_1(1) <= s, H_2(1) <= s]
    and eta_inf = E[min(H_1(1), H_2(1))]/alpha agree with the closed form of
    `nmf.theory`, and the a = 0 limit equals 1 - 4/pi^2.
 2. Term structure (alpha = 1/2): eta(x) over x in [1e-3, 1e3] for several
    loadings, with the fraction of paths in which both assets trade in (t, T].
 3. Other indices (alpha in 0.3..0.7): eta_inf by simulation, and the
    independent-clock formula (2 alpha - 1 + int F^2)/alpha for a = 0.
 4. Finite-mean contrast: compound-Poisson clocks with Pareto(1.5) jumps (mean 3,
    infinite variance); eta(t, Delta) at t = 20 over Delta in [1, 1e5].

Simulation.  Clocks come from `nmf.clocks.simulate_clocks` (exact series).  The
series is truncated after `n_jumps` terms; the omitted small jumps have expected
total mass `truncation_mass`, which is a deterministic drift to first order (their
variance is negligible).  We add that drift back, so the truncated clock is
compensated: S_j(u) ~ jumps(u) + m (1 + a) u with m the omitted rate per unit
operational time.  The first-passage undershoot with drift is
H = min(level, S(u_e-)) at the first event e whose post-event value exceeds the
level.  Both the compensated and the raw (uncompensated) undershoot are reported
for one stress case.
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import gamma as _gamma
from scipy.stats import beta as beta_dist

from common import chunk_sizes, save, se_prop                        # noqa: E402
from nmf.clocks import ClockSpec, simulate_clocks, truncation_mass   # noqa: E402
from nmf.theory import (eta_inf_half, independent_eta_inf,           # noqa: E402
                        independent_undershoot_cdf_half,
                        joint_undershoot_cdf_half)

S_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)
LOADINGS_HALF = (0.0, 0.25, 0.5, 1.0, 2.0)
N_PATHS_HALF = 30_000
X_GRID = tuple(float(x) for x in np.logspace(-3, 3, 13))
ALPHAS = (0.3, 0.4, 0.5, 0.6, 0.7)
LOADINGS_IDX = (0.0, 1.0)
N_PATHS_IDX = 20_000
HORIZON = 8.0
HORIZON_LOW_ALPHA = 12.0          # alpha = 0.3 needs a longer window (checked below)
N_JUMPS = 8_000
CHUNK = 200

CP_T = 20.0
CP_DELTAS = tuple(float(d) for d in np.logspace(0, 5, 13))
N_PATHS_CP = 20_000
CP_CHUNK = 100
CP_PARETO = 1.5                   # P(J > z) = z^{-1.5}, z >= 1: mean 3, variance infinite


# ---------------------------------------------------------------------------
# Truncation drift
# ---------------------------------------------------------------------------


def drift_rate(alpha, horizon, n_jumps):
    """Expected omitted jump mass per unit operational time, m = int_0^eps z Pi(dz).

    eps is the typical size of the n_jumps-th largest jump.  Multiplying by the
    horizon reproduces `nmf.clocks.truncation_mass`, which is asserted below.
    """
    eps = (horizon / (n_jumps * _gamma(1.0 - alpha))) ** (1.0 / alpha)
    m = alpha / (_gamma(1.0 - alpha) * (1.0 - alpha)) * eps ** (1.0 - alpha)
    assert abs(horizon * m - truncation_mass(alpha, horizon, n_jumps)) < 1e-12 * max(1.0, horizon * m)
    return m


def compensated_undershoot(paths, levels, drift):
    """Undershoots H_j(level) for a drift-compensated truncated clock.

    Events are sorted in operational time.  f_e = value just after event e, including
    drift; V_e = value just before event e.  The first event with f_e > level is the
    crossing; the crossing is continuous (H = level) if V_e >= level, otherwise the
    jump carries the clock from V_e (H = V_e).
    """
    tm = paths.times[:, None, :]
    cum = paths.cum
    n_paths, k, n_ev = cum.shape
    f = cum + drift[None, :, None] * tm
    prev = np.concatenate([np.zeros((n_paths, k, 1)), cum[:, :, :-1]], axis=2)
    V = prev + drift[None, :, None] * tm
    H = np.empty((n_paths, k, len(levels)))
    ok = np.empty((n_paths, len(levels)), dtype=bool)
    for li, lev in enumerate(levels):
        idx = (f <= lev).sum(axis=2)
        ok[:, li] = (idx < n_ev).all(axis=1)
        safe = np.minimum(idx, n_ev - 1)
        Vs = np.take_along_axis(V, safe[:, :, None], axis=2)[:, :, 0]
        H[:, :, li] = np.minimum(lev, Vs)
    return H, ok


def run_clock_config(job):
    """Simulate `n_paths` clock pairs and return undershoots at every level."""
    alpha, a, horizon, n_paths, levels, seed, compensate = job
    rng = np.random.default_rng(seed)
    spec = ClockSpec(alphas=(alpha, alpha), alpha_c=alpha, loadings=(a, a))
    m_rate = drift_rate(alpha, horizon, N_JUMPS)
    drift = np.full(2, (m_rate if compensate else 0.0) * (1.0 + a))
    H_all = np.empty((n_paths, 2, len(levels)))
    ok_all = np.empty((n_paths, len(levels)), dtype=bool)
    trunc = 0.0
    start = 0
    for c in chunk_sizes(n_paths, CHUNK):
        paths = simulate_clocks(spec, horizon, c, N_JUMPS, rng)
        trunc = max(trunc, paths.trunc_mass)
        H, ok = compensated_undershoot(paths, levels, drift)
        H_all[start:start + c] = H
        ok_all[start:start + c] = ok
        start += c
    return dict(H=H_all, ok=ok_all, trunc_mass=trunc, drift_rate=m_rate,
                horizon=horizon, n_jumps=N_JUMPS, alpha=alpha, a=a,
                compensated=compensate)


# ---------------------------------------------------------------------------
# Compound-Poisson clocks with Pareto jumps (finite mean, infinite variance)
# ---------------------------------------------------------------------------


def run_compound_poisson(job):
    """eta(t, Delta) for S_j = X_j + Z (a = 1), compound-Poisson with Pareto(1.5) jumps.

    Clock undershoots depend only on the order of the jumps, not on their times:
    the merged event sequence is i.i.d. over the labels {X_1, X_2, Z} with equal
    rates.  Each event therefore carries a label and a Pareto jump size.
    """
    n_paths, seed = job
    rng = np.random.default_rng(seed)
    t = CP_T
    levels = np.array([t] + [t + d for d in CP_DELTAS])
    T_max = levels[-1]
    n_ev = int(1.15 * T_max / 2.0) + 5000          # S_j gains ~2 per event on average
    I_all = np.empty((n_paths, len(CP_DELTAS)))
    D_all = np.empty((n_paths, len(CP_DELTAS)))
    ok_all = np.empty(n_paths, dtype=bool)
    start = 0
    for c in chunk_sizes(n_paths, CP_CHUNK):
        lab = rng.integers(0, 3, size=(c, n_ev), dtype=np.int8)       # 0:X1 1:X2 2:Z
        jump = (1.0 - rng.random((c, n_ev))) ** (-1.0 / CP_PARETO)  # P(J>z)=z^{-1.5}
        z_on = lab == 2
        c1 = jump * ((lab == 0) | z_on)
        c2 = jump * ((lab == 1) | z_on)
        cum1 = np.concatenate([np.zeros((c, 1)), np.cumsum(c1, axis=1)], axis=1)
        cum2 = np.concatenate([np.zeros((c, 1)), np.cumsum(c2, axis=1)], axis=1)
        H1 = np.empty((c, len(levels)))
        H2 = np.empty((c, len(levels)))
        okc = np.ones(c, dtype=bool)
        rows = np.arange(c)
        for li, lev in enumerate(levels):
            for cum, Hout in ((cum1, H1), (cum2, H2)):
                k = (cum <= lev).sum(axis=1)
                okc &= k <= n_ev
                Hout[:, li] = cum[rows, np.minimum(k, n_ev) - 1]
        Ht1, HT1 = H1[:, :1], H1[:, 1:]
        Ht2, HT2 = H2[:, :1], H2[:, 1:]
        inter = np.maximum(0.0, np.minimum(HT1, HT2) - np.maximum(Ht1, Ht2))
        I_all[start:start + c] = inter
        D_all[start:start + c] = HT1 - Ht1
        ok_all[start:start + c] = okc
        start += c
        del lab, jump, c1, c2, cum1, cum2
    return dict(I=I_all, D=D_all, ok=ok_all, n_events=n_ev)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------


def _independent_G(s):
    return float(independent_undershoot_cdf_half(s))


def _theory_job(job):
    kind, a, payload = job
    if kind == "eta":
        return dict(kind=kind, a=a, value=eta_inf_half(a) if a > 0 else independent_eta_inf(0.5))
    if kind == "G":
        vals = [float(joint_undershoot_cdf_half(s, a)) if a > 0 else _independent_G(s)
                for s in payload]
        return dict(kind=kind, a=a, value=vals)
    raise ValueError(kind)


def formula_check(res, theory_eta, theory_G):
    """Rows for task 1 from the level-1 undershoots."""
    H = res["H"][:, :, 0]
    ok = res["ok"][:, 0]
    H = H[ok]
    n = H.shape[0]
    a = res["a"]
    G_rows = []
    for s, th in zip(S_GRID, theory_G):
        p = float(np.mean((H[:, 0] <= s) & (H[:, 1] <= s)))
        se = float(np.sqrt(max(p * (1 - p), 0.0) / n))
        G_rows.append(dict(a=a, s=s, mc=p, se=se, theory=th,
                           z=(p - th) / se if se > 0 else float("nan")))
    mn = np.minimum(H[:, 0], H[:, 1])
    eta_mc = float(mn.mean() / 0.5)
    eta_se = float(mn.std(ddof=1) / np.sqrt(n) / 0.5)
    eta = dict(a=a, mc=eta_mc, se=eta_se, n=n, theory=theory_eta,
               diff=eta_mc - theory_eta, z=(eta_mc - theory_eta) / eta_se)
    return G_rows, eta


def main():
    started = time.time()
    rng_seed = 14_000
    out = {"config": dict(
        alpha_half=0.5, n_paths_half=N_PATHS_HALF, loadings_half=LOADINGS_HALF,
        s_grid=S_GRID, x_grid=X_GRID, alphas=ALPHAS, loadings_idx=LOADINGS_IDX,
        n_paths_idx=N_PATHS_IDX, horizon=HORIZON, horizon_low_alpha=HORIZON_LOW_ALPHA,
        n_jumps=N_JUMPS, chunk=CHUNK, cp_t=CP_T, cp_deltas=CP_DELTAS,
        n_paths_cp=N_PATHS_CP, cp_pareto=CP_PARETO, seed=rng_seed)}

    # Level grid for the clock runs: level 1 first, then t(x) = 1/(1+x)
    t_levels = [1.0 / (1.0 + x) for x in X_GRID]
    levels_half = [1.0] + t_levels

    jobs = {}
    for i, a in enumerate(LOADINGS_HALF):
        jobs[("half", a)] = (run_clock_config, (0.5, a, HORIZON, N_PATHS_HALF,
                                                 levels_half, rng_seed + i, True))
    for i, (alpha, a) in enumerate([(al, a) for al in ALPHAS for a in LOADINGS_IDX]):
        hz = HORIZON_LOW_ALPHA if alpha < 0.35 else HORIZON
        jobs[("idx", alpha, a)] = (run_clock_config, (alpha, a, hz, N_PATHS_IDX,
                                                       [1.0], rng_seed + 100 + i, True))
    # diagnostic: the same stress case without drift compensation
    jobs[("raw", 0.7, 1.0)] = (run_clock_config, (0.7, 1.0, HORIZON, N_PATHS_IDX,
                                                   [1.0], rng_seed + 200, False))
    jobs[("cp",)] = (run_compound_poisson, (N_PATHS_CP, rng_seed + 300))
    theory_jobs = {("eta", a): ("eta", a, None) for a in (0.0, 0.25, 0.5, 1.0, 2.0)}
    theory_jobs.update({("G", a): ("G", a, S_GRID) for a in (0.25, 0.5, 1.0, 2.0)})
    theory_jobs[("G", 0.0)] = ("G", 0.0, S_GRID)

    results, theory = {}, {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {k: ex.submit(fn, args) for k, (fn, args) in jobs.items()}
        tfuts = {k: ex.submit(_theory_job, v) for k, v in theory_jobs.items()}
        for k, f in futs.items():
            results[k] = f.result()
            print(f"[done] {k}", flush=True)
        for k, f in tfuts.items():
            theory[k] = f.result()
    print("[done] theory", flush=True)

    # ---- 1. formula check --------------------------------------------------
    G_rows, eta_rows = [], []
    for a in (0.0, 0.25, 0.5, 1.0, 2.0):
        th_eta = theory[("eta", a)]["value"]
        th_G = theory[("G", a)]["value"]
        g, e = formula_check(results[("half", a)], th_eta, th_G)
        G_rows += g
        eta_rows.append(e)
        print(f"a={a:<5g} eta MC={e['mc']:.5f} +/- {e['se']:.5f} theory={th_eta:.5f} "
              f"z={e['z']:+.2f}  max|z_G|={max(abs(r['z']) for r in g):.2f}", flush=True)
    out["formula_check"] = dict(G=G_rows, eta=eta_rows, n_paths=N_PATHS_HALF)

    # ---- 2. term structure -------------------------------------------------
    ts_rows = []
    for a in (0.0, 0.5, 1.0, 2.0):
        res = results[("half", a)]
        H = res["H"]
        ok1 = res["ok"][:, 0]
        for i, x in enumerate(X_GRID):
            t = t_levels[i]
            ok = ok1 & res["ok"][:, 1 + i]
            Ht = H[ok][:, :, 1 + i]
            HT = H[ok][:, :, 0]
            inter = np.maximum(0.0, np.minimum(HT[:, 0], HT[:, 1]) - np.maximum(Ht[:, 0], Ht[:, 1]))
            delta = 1.0 - t
            n = int(ok.sum())
            eta = float(inter.mean() / (0.5 * delta))
            se = float(inter.std(ddof=1) / np.sqrt(n) / (0.5 * delta))
            both = float(np.mean((HT[:, 0] > t) & (HT[:, 1] > t)))
            ts_rows.append(dict(a=a, x=x, t=t, delta=delta, eta=eta, se=se, n=n,
                                both_trade=both, both_trade_se=se_prop(both, n)))
        print(f"a={a:<5g} eta(x) = " + ", ".join(
            f"{r['eta']:.3f}" for r in ts_rows if r["a"] == a), flush=True)
    out["term_structure"] = dict(rows=ts_rows,
                                 theory_inf={str(a): theory[("eta", a)]["value"]
                                             for a in (0.0, 0.5, 1.0, 2.0)})

    # ---- 3. other indices --------------------------------------------------
    idx_rows = []
    for alpha in ALPHAS:
        for a in LOADINGS_IDX:
            res = results[("idx", alpha, a)]
            ok = res["ok"][:, 0]
            H = res["H"][ok][:, :, 0]
            mn = np.minimum(H[:, 0], H[:, 1])
            n = int(mn.size)
            eta = float(mn.mean() / alpha)
            se = float(mn.std(ddof=1) / np.sqrt(n) / alpha)
            row = dict(alpha=alpha, a=a, eta_mc=eta, se=se, n=n,
                       ok_frac=float(ok.mean()), horizon=res["horizon"],
                       n_jumps=res["n_jumps"], trunc_mass=res["trunc_mass"],
                       drift_rate=res["drift_rate"])
            if a == 0:
                th = independent_eta_inf(alpha)
                row.update(theory=th, diff=eta - th, z=(eta - th) / se)
            elif alpha == 0.5:
                th = theory[("eta", a)]["value"]
                row.update(theory=th, diff=eta - th, z=(eta - th) / se)
            idx_rows.append(row)
            print(f"alpha={alpha:<4g} a={a:<4g} eta_inf MC={eta:.5f} +/- {se:.5f} "
                  f"ok={ok.mean():.5f} trunc={res['trunc_mass']:.2e}"
                  + (f" theory={row['theory']:.5f} z={row['z']:+.2f}" if "theory" in row else ""),
                  flush=True)
    raw = results[("raw", 0.7, 1.0)]
    Hr = raw["H"][raw["ok"][:, 0]][:, :, 0]
    mr = np.minimum(Hr[:, 0], Hr[:, 1])
    Hc = results[("idx", 0.7, 1.0)]["H"][results[("idx", 0.7, 1.0)]["ok"][:, 0]][:, :, 0]
    mc = np.minimum(Hc[:, 0], Hc[:, 1])
    out["other_indices"] = dict(rows=idx_rows, stress=dict(
        alpha=0.7, a=1.0, drift_rate=raw["drift_rate"],
        raw_eta=float(mr.mean() / 0.7), raw_se=float(mr.std(ddof=1) / np.sqrt(mr.size) / 0.7),
        raw_n=int(mr.size),
        comp_eta=float(mc.mean() / 0.7), comp_se=float(mc.std(ddof=1) / np.sqrt(mc.size) / 0.7),
        comp_n=int(mc.size)))
    print(f"truncation stress (alpha=0.7, a=1): raw eta={out['other_indices']['stress']['raw_eta']:.5f}, "
          f"compensated={out['other_indices']['stress']['comp_eta']:.5f}", flush=True)

    # ---- 4. finite-mean contrast -------------------------------------------
    cp = results[("cp",)]
    ok = cp["ok"]
    I = cp["I"][ok]
    D = cp["D"][ok]
    n = I.shape[0]
    cp_rows = []
    for j, d in enumerate(CP_DELTAS):
        r = I[:, j].mean() / D[:, j].mean()
        resid = I[:, j] - r * D[:, j]
        se = float(resid.std(ddof=1) / np.sqrt(n) / D[:, j].mean())
        cp_rows.append(dict(delta=d, eta=float(r), se=se, mean_intersection=float(I[:, j].mean()),
                            mean_increment=float(D[:, j].mean()), n=n))
        print(f"CP delta={d:>9.1f} eta={r:.4f} +/- {se:.4f}", flush=True)
    out["finite_mean"] = dict(t=CP_T, rows=cp_rows, ok_frac=float(ok.mean()),
                              n_events=cp["n_events"], n_paths=n)

    save("exp14_async_epps", out, started)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
