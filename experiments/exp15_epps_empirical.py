"""Experiment 15 -- timestamp-implied attenuation eta_hat on real trade data.

For a pair (i, h) and a grid of return intervals I_k = [g_k, g_k + Delta], asset j
records the common price at its last-trade time H_j(t).  The model's covariance
attenuation is therefore eta = E sum|I_i cap I_h| / sqrt(E sum|I_i| E sum|I_h|),
and its empirical counterpart uses trade timestamps alone:

    eta_hat(Delta) = sum_k |I_i^k cap I_h^k| / sqrt( sum_k |I_i^k| * sum_k |I_h^k| ).

Stable-clock model prediction (alpha = 1/2): eta depends on x = Delta / t, with t the
clock age.  The model value for a market and Delta is mean_k eta(Delta / t_k), where
t_k = g_k measured from the clock origin (t_0 = 0 gives x = inf -> theory_inf).  The
eta(x) curves are read from results/exp14_async_epps.json (term_structure), linearly
interpolated in log10 x, with theory_inf for x > 1e3.

Data.
  Binance: one UTC day, every aggregated order is a trade, clock origin = window start.
  HOSE: one morning session 09:15:00-11:30:00, clock origin = 09:15:00.  The single
  `ato` row per symbol is the opening auction print (it is the first row of each
  symbol, 09:15:08-09:15:10) and is dropped; all other rows are continuous trades.

Also computed: the realized correlation rho_hat from previous-tick log prices on the
same intervals (uncentred), the Epps shape ratios for crypto pairs with
rho_hat(300 s) > 0.2, the HOSE ageing comparison of the two halves of the session,
and a pair bootstrap of the median eta_hat.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, load, save                                   # noqa: E402

STARTED = time.time()
DATA = ROOT / "data"
CRY_DELTAS = (1, 2, 5, 10, 30, 60, 120, 300, 600, 1800)
HOS_DELTAS = (5, 10, 20, 30, 60, 120, 300, 600)
AGE_DELTAS = (10, 30, 60)
MODEL_A = (0.0, 1.0, 2.0)
N_BOOT = 1000
SEED = 20260817
SHIFT_12H = 12 * 3600.0
HOS_SESSION_S = 8100.0           # 09:15:00 -> 11:30:00
HOS_HALF_S = 4050.0              # 09:15:00 -> 10:22:30
SHAPE_THRESH = 0.2
SHAPE_REF = 300

# ---------------------------------------------------------------------------
# Stable-clock model curves (from exp14)
# ---------------------------------------------------------------------------

EXP14 = load("exp14_async_epps")
_TS = EXP14["term_structure"]
_ROWS = pd.DataFrame(_TS["rows"])
THEORY_INF = {float(k): float(v) for k, v in _TS["theory_inf"].items()}
CURVE = {}
for _a in MODEL_A:
    _g = _ROWS[_ROWS.a == _a].sort_values("x")
    CURVE[_a] = (np.log10(_g.x.to_numpy(float)), _g.eta.to_numpy(float))
CEILING = max(float(r["eta_mc"]) for r in EXP14["other_indices"]["rows"])
_CEIL_ROW = max(EXP14["other_indices"]["rows"], key=lambda r: r["eta_mc"])
assert (_CEIL_ROW["alpha"], _CEIL_ROW["a"]) == (0.7, 1.0), _CEIL_ROW


def eta_model(a: float, delta: float, t: np.ndarray) -> np.ndarray:
    """eta(Delta / t) for clock ages t; t == 0 gives x = inf and theory_inf."""
    logx, eta = CURVE[a]
    t = np.asarray(t, float)
    x = np.where(t > 0, delta / np.where(t > 0, t, 1.0), np.inf)
    lx = np.log10(np.clip(x, 1e-3, 1e3))
    val = np.interp(lx, logx, eta)                       # clamps at x = 1e-3
    return np.where(x > 1e3, THEORY_INF[a], val)


def model_mean(a: float, delta: float, t: np.ndarray) -> float:
    return float(np.mean(eta_model(a, delta, t)))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_binance():
    man = json.loads((DATA / "binance" / "manifest.json").read_text())
    t0, t1 = man["window_start_ms"], man["window_end_ms"]
    out, notes = {}, {}
    for f in sorted((DATA / "binance").glob("*.parquet")):
        df = pd.read_parquet(f)
        n_raw = len(df)
        df = df[(df.ts_ms >= t0) & (df.ts_ms <= t1)].sort_values("ts_ms", kind="stable")
        price = df.price.to_numpy(float)
        assert (price > 0).all(), f
        times = (df.ts_ms.to_numpy(float) - t0) / 1000.0
        out[f.stem] = (times, np.log(price))
        notes[f.stem] = dict(n_rows=n_raw, n_in_window=len(df),
                             tie_share=float(np.mean(np.diff(times) == 0)))
    return out, dict(start=0.0, end=(t1 - t0) / 1000.0), notes


def load_hose():
    origin = pd.Timestamp("2026-08-17 09:15:00")
    out, notes = {}, {}
    for f in sorted((DATA / "hose").glob("*.parquet")):
        df = pd.read_parquet(f).sort_values("time", kind="stable")
        ato = df.match_type == "ato"
        assert ato.sum() == 1 and df.time[ato].iloc[0] == df.time.min(), f
        n_raw = len(df)
        df = df[~ato]
        times = (df.time - origin).dt.total_seconds().to_numpy(float)
        keep = (times >= 0) & (times <= HOS_SESSION_S)
        times, price = times[keep], df.price.to_numpy(float)[keep]
        assert (price > 0).all(), f
        out[f.stem] = (times, np.log(price))
        notes[f.stem] = dict(n_rows=n_raw, n_dropped_ato=int(ato.sum()),
                             n_trades=len(times),
                             tie_share=float(np.mean(np.diff(times) == 0)))
    return out, dict(start=0.0, end=HOS_SESSION_S), notes


# ---------------------------------------------------------------------------
# Grid statistics
# ---------------------------------------------------------------------------


def grid(data, start, end, delta):
    """Grid g_k = start + k*delta and the last-trade times/log prices H_j(g_k), P_j(g_k)."""
    K = int(np.floor((end - start) / delta + 1e-9))
    g = start + delta * np.arange(K + 1, dtype=float)
    names = list(data)
    Hs = np.full((len(names), K + 1), np.nan)
    Ps = np.full((len(names), K + 1), np.nan)
    for s, nm in enumerate(names):
        times, lp = data[nm]
        idx = np.searchsorted(times, g, side="right") - 1
        ok = idx >= 0
        ic = np.where(ok, idx, 0)
        Hs[s] = np.where(ok, times[ic], np.nan)
        Ps[s] = np.where(ok, lp[ic], np.nan)
    return g, Hs, Ps


def valid_mask(Hs, i, h):
    """Intervals whose start has both assets' last trade defined (ends are then defined too)."""
    return np.isfinite(Hs[i, :-1]) & np.isfinite(Hs[h, :-1])


def pair_stats(Hs, Ps, i, h):
    """eta_hat, uncentred rho_hat and number of valid intervals for the pair (i, h)."""
    m = valid_mask(Hs, i, h)
    a0, a1 = Hs[i, :-1][m], Hs[i, 1:][m]
    b0, b1 = Hs[h, :-1][m], Hs[h, 1:][m]
    n_int = int(m.sum())
    if n_int == 0:
        return np.nan, np.nan, 0
    inter = np.maximum(0.0, np.minimum(a1, b1) - np.maximum(a0, b0)).sum()
    la, lb = (a1 - a0).sum(), (b1 - b0).sum()
    eta = inter / np.sqrt(la * lb) if la > 0 and lb > 0 else np.nan
    ra = (Ps[i, 1:] - Ps[i, :-1])[m]
    rb = (Ps[h, 1:] - Ps[h, :-1])[m]
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    rho = (ra * rb).sum() / den if den > 0 else np.nan
    return float(eta), float(rho), n_int


def boot_median_ci(vals, rng):
    v = vals[np.isfinite(vals)]
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    return np.percentile(np.median(v[idx], axis=1), [2.5, 97.5])


# ---------------------------------------------------------------------------
# Market analysis
# ---------------------------------------------------------------------------


def analyse_market(label, data, span, deltas, rng, shift12=False):
    names = list(data)
    pairs = list(itertools.combinations(range(len(names)), 2))
    n_p, n_d = len(pairs), len(deltas)
    ETA = np.full((n_d, n_p), np.nan)
    RHO = np.full((n_d, n_p), np.nan)
    NINT = np.zeros((n_d, n_p), dtype=int)
    per_delta = []
    for di, d in enumerate(deltas):
        g, Hs, Ps = grid(data, span["start"], span["end"], d)
        t_all = g[:-1] - span["start"]            # clock age at interval start
        for p, (i, h) in enumerate(pairs):
            ETA[di, p], RHO[di, p], NINT[di, p] = pair_stats(Hs, Ps, i, h)
        eta_d = ETA[di]
        rep = int(np.nanargmin(np.abs(eta_d - np.nanmedian(eta_d))))
        mrep = valid_mask(Hs, *pairs[rep])
        entry = dict(delta=d, n_grid_intervals=int(len(t_all)),
                     rep_pair=[names[pairs[rep][0]], names[pairs[rep][1]]],
                     model={}, model_rep={}, model_12h={})
        for a in MODEL_A:
            entry["model"][a] = model_mean(a, d, t_all)
            entry["model_rep"][a] = model_mean(a, d, t_all[mrep])
            if shift12:
                entry["model_12h"][a] = model_mean(a, d, t_all + SHIFT_12H)
        per_delta.append(entry)
        print(f"  [{label}] Delta={d:>5}s  eta median={np.nanmedian(eta_d):.4f}  "
              f"rho median={np.nanmedian(RHO[di]):.4f}  "
              f"model a=0/1/2={entry['model'][0.0]:.4f}/{entry['model'][1.0]:.4f}/"
              f"{entry['model'][2.0]:.4f}  nan={int(np.isnan(eta_d).sum())}", flush=True)

    summary = []
    for di, d in enumerate(deltas):
        e = ETA[di]
        ef = e[np.isfinite(e)]
        ci = boot_median_ci(e, rng)
        pdl = per_delta[di]
        summary.append(dict(
            delta=d, n_pairs=int(len(ef)),
            eta_median=float(np.median(ef)),
            eta_q25=float(np.percentile(ef, 25)),
            eta_q75=float(np.percentile(ef, 75)),
            eta_boot95=[float(ci[0]), float(ci[1])],
            rho_median=float(np.nanmedian(RHO[di])),
            n_int_median=float(np.median(NINT[di])),
            share_above_ceiling=float(np.mean(ef > CEILING)),
            share_above_model_a2=float(np.mean(ef > pdl["model"][2.0])),
            model={str(a): pdl["model"][a] for a in MODEL_A},
            model_rep_pair={str(a): pdl["model_rep"][a] for a in MODEL_A},
            model_12h={str(a): pdl["model_12h"][a] for a in MODEL_A} if shift12 else None,
            rep_pair=pdl["rep_pair"],
        ))
    return dict(delta=list(deltas), pairs=[[names[i], names[h]] for i, h in pairs],
                eta=ETA.tolist(), rho=RHO.tolist(), n_int=NINT.tolist(),
                summary=summary)


# ---------------------------------------------------------------------------
# Epps shape (crypto)
# ---------------------------------------------------------------------------


def epps_shape(res):
    deltas = res["delta"]
    E = np.array(res["eta"])
    R = np.array(res["rho"])
    i_ref = deltas.index(SHAPE_REF)
    sel = np.where(R[i_ref] > SHAPE_THRESH)[0]
    assert np.all(E[i_ref, sel] > 0)
    Rr = R[:, sel] / R[i_ref, sel]                       # (n_delta, n_sel)
    Re = E[:, sel] / E[i_ref, sel]
    out = dict(n_pairs=int(len(sel)), threshold=SHAPE_THRESH, ref_delta=SHAPE_REF,
               pairs=[res["pairs"][p] for p in sel],
               delta=deltas,
               R_rho_median=np.median(Rr, axis=1).tolist(),
               R_eta_median=np.median(Re, axis=1).tolist(),
               R_rho_q25=np.percentile(Rr, 25, axis=1).tolist(),
               R_rho_q75=np.percentile(Rr, 75, axis=1).tolist(),
               R_eta_q25=np.percentile(Re, 25, axis=1).tolist(),
               R_eta_q75=np.percentile(Re, 75, axis=1).tolist(),
               ratio_median={}, spearman=None, spearman_p=None)
    for d in (1, 10, 60):
        j = deltas.index(d)
        out["ratio_median"][str(d)] = float(np.median(Rr[j] / Re[j]))
    rho_s, p_s = stats.spearmanr(Rr.T.ravel(), Re.T.ravel())
    out["spearman"], out["spearman_p"] = float(rho_s), float(p_s)
    out["spearman_n_points"] = int(Rr.size)
    # all crypto pairs, for transparency
    Ra = R[:, :] / R[i_ref, :]
    Ea = E[:, :] / E[i_ref, :]
    out["spearman_all_pairs"] = float(stats.spearmanr(Ra.T.ravel(), Ea.T.ravel())[0])
    return out


# ---------------------------------------------------------------------------
# HOSE ageing
# ---------------------------------------------------------------------------


def ageing(data, rng):
    names = list(data)
    pairs = list(itertools.combinations(range(len(names)), 2))
    counts = {}
    for nm in names:
        times = data[nm][0]
        counts[nm] = dict(early=int(np.sum(times < HOS_HALF_S)),
                          late=int(np.sum(times >= HOS_HALF_S)))
    out = {}
    for d in AGE_DELTAS:
        halves = {}
        for lab, (s, e) in {"early": (0.0, HOS_HALF_S),
                            "late": (HOS_HALF_S, HOS_SESSION_S)}.items():
            g, Hs, Ps = grid(data, s, e, d)
            eta = np.array([pair_stats(Hs, Ps, i, h)[0] for i, h in pairs])
            t_all = g[:-1]                              # clock age from 09:15:00
            halves[lab] = dict(eta=eta, model_a1=model_mean(1.0, d, t_all),
                               model_a0=model_mean(0.0, d, t_all),
                               n_int=int(len(t_all)))
        diff = halves["late"]["eta"] - halves["early"]["eta"]
        nz = diff[np.isfinite(diff) & (diff != 0)]
        n_pos = int(np.sum(nz > 0))
        p = stats.binomtest(n_pos, len(nz), 0.5).pvalue
        ci = boot_median_ci(diff, rng)
        out[str(d)] = dict(
            n_pairs=int(np.isfinite(diff).sum()),
            eta_early_median=float(np.nanmedian(halves["early"]["eta"])),
            eta_late_median=float(np.nanmedian(halves["late"]["eta"])),
            diff_median=float(np.nanmedian(diff)),
            diff_boot95=[float(ci[0]), float(ci[1])],
            n_positive=n_pos, n_nonzero=int(len(nz)), sign_p=float(p),
            model_a1_early=halves["early"]["model_a1"],
            model_a1_late=halves["late"]["model_a1"],
            model_a1_diff=halves["late"]["model_a1"] - halves["early"]["model_a1"],
            model_a0_early=halves["early"]["model_a0"],
            model_a0_late=halves["late"]["model_a0"],
            n_int_early=halves["early"]["n_int"], n_int_late=halves["late"]["n_int"],
        )
    tc_e = np.array([c["early"] for c in counts.values()])
    tc_l = np.array([c["late"] for c in counts.values()])
    out["trades_per_symbol"] = dict(early_median=float(np.median(tc_e)),
                                    late_median=float(np.median(tc_l)),
                                    early_min=int(tc_e.min()), late_min=int(tc_l.min()),
                                    counts=counts)
    return out


# ---------------------------------------------------------------------------


def main():
    rng = np.random.default_rng(SEED)
    cry_data, cry_span, cry_notes = load_binance()
    hos_data, hos_span, hos_notes = load_hose()
    print(f"binance symbols={len(cry_data)} hose symbols={len(hos_data)}", flush=True)

    print("crypto:", flush=True)
    cry = analyse_market("crypto", cry_data, cry_span, CRY_DELTAS, rng, shift12=True)
    cry["shape"] = epps_shape(cry)
    print("hose:", flush=True)
    hos = analyse_market("hose", hos_data, hos_span, HOS_DELTAS, rng)
    print("hose ageing:", flush=True)
    age = ageing(hos_data, rng)

    payload = dict(
        config=dict(crypto_deltas=CRY_DELTAS, hose_deltas=HOS_DELTAS, age_deltas=AGE_DELTAS,
                    n_boot=N_BOOT, seed=SEED, shift_12h_s=SHIFT_12H,
                    hose_half_s=HOS_HALF_S, hose_session_s=HOS_SESSION_S,
                    model_source="results/exp14_async_epps.json term_structure",
                    model_interval_set="all grid intervals k (t_k = g_k from clock origin); "
                                       "model_rep_pair uses the valid intervals of the "
                                       "pair whose eta_hat is closest to the cross-pair median"),
        ceiling=CEILING, ceiling_source="exp14 other_indices max eta_mc (alpha=0.7, a=1)",
        crypto=cry, hose=hos, hose_ageing=age,
        data_notes=dict(binance=cry_notes, hose=hos_notes),
    )
    save("exp15_epps_empirical", payload, STARTED)

    print("\nSummary (median [IQR] eta_hat; median rho_hat; model a=0 / a=2):")
    for label, res in (("crypto", cry), ("hose", hos)):
        for s in res["summary"]:
            print(f"  {label:6s} D={s['delta']:>5}  eta={s['eta_median']:.4f} "
                  f"[{s['eta_q25']:.4f},{s['eta_q75']:.4f}]  rho={s['rho_median']:.4f}  "
                  f"a0={s['model']['0.0']:.4f} a2={s['model']['2.0']:.4f}  "
                  f"aboveCeil={s['share_above_ceiling']:.3f} aboveA2={s['share_above_model_a2']:.3f}")
    sh = cry["shape"]
    print(f"Epps shape: n={sh['n_pairs']} spearman={sh['spearman']:.3f} "
          f"ratio(1,10,60)={sh['ratio_median']}")


if __name__ == "__main__":
    main()
