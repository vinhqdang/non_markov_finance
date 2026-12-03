"""Experiment 16 -- sampling distribution of the path-wise statistic eta_hat under stable clocks.

Exp15 compares the empirical eta_hat of real trade data with a model value that is a
mean over intervals of the exp14 term-structure curve.  Here the model side is the
distribution of the same single-path statistic that is computed on data:

    eta_hat = sum_k |I_1^k cap I_2^k| / sqrt( sum_k |I_1^k| * sum_k |I_2^k| ),
    I_j^k = (H_j(g_k), H_j(g_{k+1})].

Clocks S_j = X_j + a Z, all alpha-stable (common index alpha), drift-compensated for the
omitted small jumps exactly as in exp14.  The session is normalised to length 1: a market
with session length T and interval Delta has K = floor(T/Delta) intervals and levels
g_k = k * Delta/T, k = 0..K.  Both markets of exp15 are covered:
    crypto: T = 86400, Delta in (60, 300, 1800)
    hose:   T = 8100,  Delta in (10, 30, 60, 300, 600)

Two variants of the statistic are computed per path:
    excl : intervals k = 1..K-1, matching the data convention (the first interval has no
           prior trade at the origin, so it is invalid in the data);
    incl : intervals k = 0..K-1, where H_j(g_0) = 0 in the model.

A path is dropped for a grid if a clock has not passed the top level g_K within the
operational horizon.  If more than 1% of paths are dropped for any grid of a configuration,
the horizon of that configuration is doubled (up to HORIZON_MAX) and the configuration
is rerun with the same seed.

Undershoots for all levels of a grid come from one np.searchsorted per path and clock.  The
compensated post-event values f_e are nondecreasing in event order, so the number of events
with f_e <= g equals searchsorted(f, g, side='right').
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import gamma as _gamma

from common import chunk_sizes, load, save                             # noqa: E402
from exp14_async_epps import CHUNK, N_JUMPS, drift_rate                # noqa: E402
from nmf.clocks import ClockSpec, simulate_clocks                      # noqa: E402

ALPHAS = (0.5, 0.7, 0.9)
LOADINGS = (0.0, 1.0, 2.0, 5.0)
N_PATHS = 3000
HORIZON = 8.0
HORIZON_MAX = 32.0
DROP_LIMIT = 0.01
SEED_BASE = 16_000
MARKETS = {"crypto": (86400.0, (60, 300, 1800)),
           "hose": (8100.0, (10, 30, 60, 300, 600))}
GRIDS = [(m, T, d) for m, (T, ds) in MARKETS.items() for d in ds]
QS = (0.01, 0.05, 0.5, 0.95, 0.99)


# ---------------------------------------------------------------------------
# Grid and statistic
# ---------------------------------------------------------------------------


def levels(T, d):
    """K intervals, normalised Delta, and levels g_k = k * Delta / T for k = 0..K."""
    K = int(np.floor(T / d + 1e-9))
    dn = d / T
    return K, dn, np.arange(K + 1, dtype=float) * dn


def eta_from_H(H, start):
    """eta_hat from undershoots H (2, K+1), using intervals k = start..K-1."""
    A = H[:, start:-1]
    B = H[:, start + 1:]
    inter = np.maximum(0.0, np.minimum(B[0], B[1]) - np.maximum(A[0], A[1])).sum()
    la = (B[0] - A[0]).sum()
    lb = (B[1] - A[1]).sum()
    if la <= 0 or lb <= 0:
        return np.nan
    return inter / np.sqrt(la * lb)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def run_config(job):
    alpha, a, horizon, n_paths, seed = job
    rng = np.random.default_rng(seed)
    spec = ClockSpec(alphas=(alpha, alpha), alpha_c=alpha, loadings=(a, a))
    m_rate = drift_rate(alpha, horizon, N_JUMPS)
    drift = np.full(2, m_rate * (1.0 + a))
    lv = {g: levels(g[1], g[2]) for g in GRIDS}
    top_K, top_dn, top_g = lv[("crypto", 86400.0, 60)]     # top level = 1 (Binance Delta=60)
    eta_ex = {g: np.full(n_paths, np.nan) for g in GRIDS}
    eta_in = {g: np.full(n_paths, np.nan) for g in GRIDS}
    ok = {g: np.zeros(n_paths, dtype=bool) for g in GRIDS}
    min_dH = np.inf
    drift_top = np.full((n_paths, 2), np.nan)
    trunc = 0.0
    start = 0
    for c in chunk_sizes(n_paths, CHUNK):
        paths = simulate_clocks(spec, horizon, c, N_JUMPS, rng)
        trunc = max(trunc, paths.trunc_mass)
        tm = paths.times                                   # (c, E)
        cum = paths.cum                                    # (c, 2, E)
        E = tm.shape[1]
        f = cum + drift[None, :, None] * tm[:, None, :]    # nondecreasing in event order
        prev = np.concatenate([np.zeros((c, 2, 1)), cum[:, :, :-1]], axis=2)
        V = prev + drift[None, :, None] * tm[:, None, :]   # compensated value just before event
        for p in range(c):
            row = start + p
            idx_top = [np.searchsorted(f[p, j], top_g[-1], side="right") for j in range(2)]
            for j in range(2):
                if idx_top[j] < E:
                    drift_top[row, j] = drift[j] * tm[p, idx_top[j]]
            for g in GRIDS:
                K, dn, gl = lv[g]
                Hs = np.empty((2, K + 1))
                good = True
                for j in range(2):
                    idx = np.searchsorted(f[p, j], gl, side="right")
                    if idx[-1] >= E:
                        good = False
                        break
                    Hs[j] = np.minimum(gl, V[p, j, idx])
                if not good:
                    continue
                ok[g][row] = True
                min_dH = min(min_dH, float(np.min(np.diff(Hs, axis=1))))
                eta_ex[g][row] = eta_from_H(Hs, 1)
                eta_in[g][row] = eta_from_H(Hs, 0)
        start += c
    # approximate residual sd of the omitted (below eps) jumps at level 1, in clock units
    eps = (horizon / (N_JUMPS * _gamma(1.0 - alpha))) ** (1.0 / alpha)
    resid_var = horizon * (1.0 + a * a) * alpha / _gamma(1.0 - alpha) * eps ** (2.0 - alpha) / (2.0 - alpha)
    return dict(alpha=alpha, a=a, horizon=horizon, seed=seed, n_paths=n_paths,
                drift_rate=m_rate, drift=float(drift[0]), trunc_mass=trunc,
                eps=eps, resid_sd=float(np.sqrt(resid_var)), min_dH=min_dH,
                eta_ex=eta_ex, eta_in=eta_in, ok=ok, drift_top=drift_top)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def qstats(x):
    x = x[np.isfinite(x)]
    q = np.percentile(x, [100 * p for p in QS])
    return dict(n=int(x.size), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                q01=float(q[0]), q05=float(q[1]), q50=float(q[2]), q95=float(q[3]),
                q99=float(q[4]), max=float(x.max()))


def compare_data(E15, market, delta, ex_vals, sanity_mean=None):
    block = E15[market]
    di = block["delta"].index(delta)
    obs = np.asarray(block["eta"][di], float)
    obs = obs[np.isfinite(obs)]
    obs_med = float(np.median(obs))
    assert abs(obs_med - block["summary"][di]["eta_median"]) < 1e-9
    q99 = float(np.percentile(ex_vals, 99))
    return dict(n_data_pairs=int(obs.size), obs_median=obs_med,
                tail_prob_ge_obs_median=float(np.mean(ex_vals >= obs_med)),
                share_data_above_model_q99=float(np.mean(obs > q99)),
                exp15_model_mean_a0=float(block["summary"][di]["model"]["0.0"]))


def summarize(res, E15):
    out_grids = []
    for g in GRIDS:
        market, T, d = g
        K, dn, _ = levels(T, d)
        valid = res["ok"][g]
        n_valid = int(valid.sum())
        drop = 1.0 - n_valid / res["n_paths"]
        ex = res["eta_ex"][g][valid]
        ex_f = ex[np.isfinite(ex)]
        inc = res["eta_in"][g][valid]
        inc_f = inc[np.isfinite(inc)]
        row = dict(market=market, delta=d, K=K, delta_norm=dn, n_valid=n_valid,
                   drop_frac=drop, n_nan=int(ex.size - ex_f.size),
                   excl=qstats(ex), incl=qstats(inc),
                   data=compare_data(E15, market, d, ex_f))
        if res["alpha"] == 0.5 and res["a"] == 0.0:
            row["sanity_incl_mean"] = float(inc_f.mean())
            row["sanity_excl_mean"] = float(ex_f.mean())
        out_grids.append(row)
    dt = res["drift_top"]
    dt = dt[np.isfinite(dt).all(axis=1)].ravel()
    return dict(alpha=res["alpha"], a=res["a"], horizon=res["horizon"], seed=res["seed"],
                n_paths=res["n_paths"], n_jumps=N_JUMPS,
                drift_rate=res["drift_rate"], drift_per_clock=res["drift"],
                trunc_mass=res["trunc_mass"], min_dH=res["min_dH"],
                drift_at_level1=dict(median=float(np.median(dt)),
                                     q99=float(np.percentile(dt, 99)),
                                     max=float(dt.max())),
                eps_typical_jump=res["eps"], resid_sd_at_level1=res["resid_sd"],
                max_drop=max(r["drop_frac"] for r in out_grids),
                grids=out_grids)


# ---------------------------------------------------------------------------
# Cross-sectional analysis: median over pairs on one simulated market
# ---------------------------------------------------------------------------
# Pairs of N symbols share clocks and the common shock Z, so their eta_hat values are
# dependent.  The null for the cross-sectional median is therefore taken on one simulated
# market of N jointly simulated clocks, S_j = X_j + a Z with drift compensation as above.

CS_MARKETS = {"hose": dict(N=32, T=8100.0, deltas=(30, 60, 300, 600)),
              "crypto": dict(N=21, T=86400.0, deltas=(60, 300, 1800))}   # crypto = Binance
CS_MARKETS_N = 300
CS_CHUNK = 4          # markets per simulate_clocks call (memory bound for N=32)
CS_SEED_BASE = 26_000
CS_THRESH = 0.826
CS_QS = (0.01, 0.05, 0.5, 0.95, 0.99)


def pair_eta_matrix(H, start=1):
    """eta_hat for all pairs (i, j) of clocks from undershoots H (N, K+1), intervals start..K-1."""
    A = H[:, start:-1]
    B = H[:, start + 1:]
    lo = np.maximum(A[:, None, :], A[None, :, :])
    hi = np.minimum(B[:, None, :], B[None, :, :])
    inter = np.maximum(0.0, hi - lo).sum(axis=2)
    la = (B - A).sum(axis=1)
    bad = la <= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = inter / np.sqrt(np.outer(la, la))
    eta[bad[:, None] | bad[None, :]] = np.nan
    return eta


def run_cross_section_job(job):
    """One market (hose or crypto) for one (alpha, a): simulate CS_MARKETS_N markets, keep the
    per-market median and share of pair eta_hat above CS_THRESH, for each Delta."""
    name, alpha, a, horizon0, seed = job
    spec_m = CS_MARKETS[name]
    N, T, deltas = spec_m["N"], spec_m["T"], spec_m["deltas"]
    n_markets = CS_MARKETS_N
    iu = np.triu_indices(N, 1)
    lv = {d: levels(T, d) for d in deltas}
    horizon = horizon0
    while True:
        rng = np.random.default_rng(seed)
        spec = ClockSpec(alphas=(alpha,) * N, alpha_c=alpha, loadings=(a,) * N)
        m_rate = drift_rate(alpha, horizon, N_JUMPS)
        drift = np.full(N, m_rate * (1.0 + a))
        med = {d: np.full(n_markets, np.nan) for d in deltas}
        share = {d: np.full(n_markets, np.nan) for d in deltas}
        ok = {d: np.zeros(n_markets, dtype=bool) for d in deltas}
        nan_pairs = {d: 0 for d in deltas}
        pair_sum = {d: 0.0 for d in deltas}
        pair_cnt = {d: 0 for d in deltas}
        trunc = 0.0
        start = 0
        for c in chunk_sizes(n_markets, CS_CHUNK):
            paths = simulate_clocks(spec, horizon, c, N_JUMPS, rng)
            trunc = max(trunc, paths.trunc_mass)
            tm = paths.times
            cum = paths.cum
            E = tm.shape[1]
            f = cum + drift[None, :, None] * tm[:, None, :]
            prev = np.concatenate([np.zeros((c, N, 1)), cum[:, :, :-1]], axis=2)
            V = prev + drift[None, :, None] * tm[:, None, :]
            for p in range(c):
                row = start + p
                for d in deltas:
                    K, dn, gl = lv[d]
                    Hs = np.empty((N, K + 1))
                    good = True
                    for j in range(N):
                        idx = np.searchsorted(f[p, j], gl, side="right")
                        if idx[-1] >= E:
                            good = False
                            break
                        Hs[j] = np.minimum(gl, V[p, j, idx])
                    if not good:
                        continue
                    ok[d][row] = True
                    vals = pair_eta_matrix(Hs, 1)[iu]
                    fin = vals[np.isfinite(vals)]
                    nan_pairs[d] += int(vals.size - fin.size)
                    if fin.size == 0:
                        continue
                    med[d][row] = float(np.median(fin))
                    share[d][row] = float(np.mean(fin > CS_THRESH))
                    pair_sum[d] += float(fin.sum())
                    pair_cnt[d] += int(fin.size)
            start += c
        drop = {d: 1.0 - float(ok[d].mean()) for d in deltas}
        if max(drop.values()) > DROP_LIMIT and horizon < HORIZON_MAX:
            horizon *= 2.0
            print(f"[cs] {name} alpha={alpha} a={a}: drop > 1%, rerun with horizon={horizon:g}",
                  flush=True)
            continue
        break
    return dict(name=name, alpha=alpha, a=a, N=N, T=T, horizon=horizon, seed=seed,
                n_markets=n_markets, n_jumps=N_JUMPS, drift_rate=m_rate, trunc_mass=trunc,
                per_delta={d: dict(delta=d, K=lv[d][0], drop_frac=drop[d],
                                   n_valid=int(ok[d].sum()), nan_pairs=nan_pairs[d],
                                   median=med[d], share=share[d],
                                   pair_mean=pair_sum[d] / max(pair_cnt[d], 1),
                                   n_pair_values=pair_cnt[d])
                           for d in deltas})


def summarize_cross_section(res, E15):
    E = E15[res["name"]]
    out = []
    for d, r in res["per_delta"].items():
        di = E["delta"].index(d)
        obs = np.asarray(E["eta"][di], float)
        obs = obs[np.isfinite(obs)]
        obs_med = float(np.median(obs))
        assert abs(obs_med - E["summary"][di]["eta_median"]) < 1e-9
        m = np.asarray(r["median"], float)
        m = m[np.isfinite(m)]
        sh = np.asarray(r["share"], float)
        sh = sh[np.isfinite(sh)]
        qv = np.percentile(m, [100 * q for q in CS_QS])
        out.append(dict(
            delta=d, K=r["K"], drop_frac=r["drop_frac"], n_valid=r["n_valid"],
            nan_pair_frac=r["nan_pairs"] / max(r["n_valid"] * (res["N"] * (res["N"] - 1) // 2), 1),
            sim_median_q=dict(zip(["q01", "q05", "q50", "q95", "q99"], map(float, qv))),
            sim_median_max=float(m.max()),
            sim_median_mean=float(m.mean()),
            observed_median=obs_med,
            n_observed_pairs=int(obs.size),
            tail_count=int(np.sum(m >= obs_med)),
            tail_prob=float(np.mean(m >= obs_med)),
            sim_share_above_thresh_mean=float(sh.mean()),
            observed_share_above_thresh=float(np.mean(obs > CS_THRESH)),
            pair_mean_sim=r["pair_mean"],
            median_by_market=[float(x) for x in r["median"]],
        ))
    return dict(market=res["name"], alpha=res["alpha"], a=res["a"], N=res["N"], T=res["T"],
                horizon=res["horizon"], seed=res["seed"], n_markets=res["n_markets"],
                n_jumps=res["n_jumps"], drift_rate=res["drift_rate"],
                trunc_mass=res["trunc_mass"], grids=out)



# ---------------------------------------------------------------------------


def main():
    started = time.time()
    E15 = load("exp15_epps_empirical")
    configs = [(al, a) for al in ALPHAS for a in LOADINGS]
    seeds = {c: SEED_BASE + 100 * i + j for i, al in enumerate(ALPHAS)
             for j, a in enumerate(LOADINGS) for c in [(al, a)]}
    horizons = {c: HORIZON for c in configs}
    pending = list(configs)
    raw = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        while pending:
            futs = {c: ex.submit(run_config, (c[0], c[1], horizons[c], N_PATHS, seeds[c]))
                    for c in pending}
            again = []
            for c, f in futs.items():
                res = f.result()
                raw[c] = res
                s_max = max(float(1.0 - raw[c]["ok"][g].mean()) for g in GRIDS)
                print(f"[done] alpha={c[0]} a={c[1]} horizon={horizons[c]:g} "
                      f"max drop={s_max:.4f} min dH={res['min_dH']:.2e} "
                      f"trunc={res['trunc_mass']:.2e} resid_sd={res['resid_sd']:.2e}", flush=True)
                if s_max > DROP_LIMIT and horizons[c] < HORIZON_MAX:
                    horizons[c] *= 2.0
                    again.append(c)
                    print(f"       drop > 1%: rerunning with horizon={horizons[c]:g}", flush=True)
            pending = again

    cfg_out = []
    for c in configs:
        cfg_out.append(summarize(raw[c], E15))

    # cross-sectional analysis, started from the final pair horizon of each configuration
    cs_jobs = []
    for i, al in enumerate(ALPHAS):
        for j, a in enumerate(LOADINGS):
            for name in CS_MARKETS:
                seed = CS_SEED_BASE + 100 * i + j + (1000 if name == "crypto" else 0)
                cs_jobs.append((name, al, a, raw[(al, a)]["horizon"], seed))
    cs_res = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_cross_section_job, cs_jobs):
            cs_res.append(r)
            print(f"[cs done] {r['name']} alpha={r['alpha']} a={r['a']} horizon={r['horizon']:g} "
                  f"max drop={max(v['drop_frac'] for v in r['per_delta'].values()):.4f} "
                  f"trunc={r['trunc_mass']:.2e}", flush=True)
    cs_sum = [summarize_cross_section(r, E15) for r in cs_res]
    cs_sum.sort(key=lambda r: (r["market"], r["alpha"], r["a"]))
    # sanity: marginal per-pair mean of the cross-section vs the pair analysis (same horizon
    # and drift conventions, excl statistic)
    cs_sanity = []
    for r in cs_sum:
        pr = next(x for x in cfg_out if x["alpha"] == r["alpha"] and x["a"] == r["a"])
        for g in r["grids"]:
            pg = next(x for x in pr["grids"] if x["market"] == r["market"] and x["delta"] == g["delta"])
            cs_sanity.append(dict(market=r["market"], alpha=r["alpha"], a=r["a"], delta=g["delta"],
                                  pair_mean_crosssection=g["pair_mean_sim"],
                                  pair_mean_pairwise=pg["excl"]["mean"],
                                  pair_sd_pairwise=pg["excl"]["sd"],
                                  horizon_crosssection=r["horizon"], horizon_pairwise=pr["horizon"]))
    # sanity: alpha=0.5, a=0 mean including k=0 against exp15 mean-based model
    sanity = []
    for row in next(r for r in cfg_out if r["alpha"] == 0.5 and r["a"] == 0.0)["grids"]:
        sanity.append(dict(market=row["market"], delta=row["delta"],
                           pathwise_mean_incl=row["incl"]["mean"],
                           pathwise_mean_excl=row["excl"]["mean"],
                           exp15_model_mean_a0=row["data"]["exp15_model_mean_a0"]))
    # alpha = 0.9 truncation check
    trunc_check = [dict(a=r["a"], horizon=r["horizon"], drift_per_clock=r["drift_per_clock"],
                        drift_at_level1=r["drift_at_level1"],
                        resid_sd_at_level1=r["resid_sd_at_level1"], trunc_mass=r["trunc_mass"],
                        eps=r["eps_typical_jump"])
                       for r in cfg_out if r["alpha"] == 0.9]

    payload = dict(
        config=dict(alphas=ALPHAS, loadings=LOADINGS, n_paths=N_PATHS, horizon_init=HORIZON,
                    horizon_max=HORIZON_MAX, drop_limit=DROP_LIMIT, n_jumps=N_JUMPS,
                    chunk=CHUNK, markets={k: dict(T=v[0], deltas=v[1]) for k, v in MARKETS.items()},
                    seeds={f"{al}_{a}": s for (al, a), s in seeds.items()},
                    statistic="eta_hat over intervals k=1..K-1 (excl) and k=0..K-1 (incl)",
                    data_source="results/exp15_epps_empirical.json"),
        configs=cfg_out,
        sanity_alpha05_a0=sanity,
        truncation_alpha09=trunc_check,
    )
    payload["cross_section"] = dict(
        config=dict(markets={k: dict(N=v["N"], T=v["T"], deltas=v["deltas"])
                             for k, v in CS_MARKETS.items()},
                    n_markets=CS_MARKETS_N, n_jumps=N_JUMPS, chunk=CS_CHUNK,
                    seeds={f"{r['market']}_{r['alpha']}_{r['a']}": r["seed"] for r in cs_sum},
                    thresh=CS_THRESH,
                    statistic="eta_hat excl (k=1..K-1) for all pairs of one simulated market; "
                              "median over finite pairs; share of finite pairs above thresh",
                    null="one simulated market of N clocks S_j = X_j + a Z, drift-compensated"),
        results=cs_sum,
        sanity_pair_mean=cs_sanity,
    )
    save("exp16_epps_pathwise", payload, started)

    print("\nmarket  delta  alpha   a    med    q99    max   obsMed  tailP  shareQ99  mean_incl  drop")
    for r in cfg_out:
        for g in r["grids"]:
            print(f"{g['market']:6s} {g['delta']:5d} {r['alpha']:5.2f} {r['a']:4.1f} "
                  f"{g['excl']['q50']:.4f} {g['excl']['q99']:.4f} {g['excl']['max']:.4f} "
                  f"{g['data']['obs_median']:.4f} {g['data']['tail_prob_ge_obs_median']:.4f} "
                  f"{g['data']['share_data_above_model_q99']:.4f} {g['incl']['mean']:.4f} "
                  f"{g['drop_frac']:.4f}")

    print("\ncross-section: market alpha a delta  q50 q99 max | obsMed tail(n/N) | shareSim shareObs | drop")
    for r in cs_sum:
        for g in r["grids"]:
            q = g["sim_median_q"]
            print(f"{r['market']:6s} {r['alpha']:5.2f} {r['a']:4.1f} {g['delta']:5d}  "
                  f"{q['q50']:.4f} {q['q99']:.4f} {g['sim_median_max']:.4f} | "
                  f"{g['observed_median']:.4f} {g['tail_count']:4d}/{g['n_valid']} | "
                  f"{g['sim_share_above_thresh_mean']:.4f} {g['observed_share_above_thresh']:.4f} | "
                  f"{g['drop_frac']:.4f}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
