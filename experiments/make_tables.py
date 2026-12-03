"""Emit LaTeX macros and tables from the saved experiment outputs.

Writes paper/results_macros.tex (numbers) and paper/tab_*.tex (tables), which
main.tex inputs.  No numeric result is ever typed into the manuscript by hand:
re-running the experiments and this script regenerates every figure in the text.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, RESULTS                                   # noqa: E402

PAPER = ROOT / "paper"
PAPER.mkdir(exist_ok=True)
MACROS: dict[str, str] = {}


def mac(name, value, fmt="{}"):
    MACROS[name] = fmt.format(value)


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def esc(s):
    return str(s).replace("_", r"\_").replace("&", r"\&")


def si(x, nd=0):
    """Thousands-separated integer for LaTeX."""
    return f"{int(round(x)):,}".replace(",", r"{,}")


def sci(x, sig=1):
    """Render a small number as LaTeX math, e.g. 6.7e-16 -> $6.7\\times10^{-16}$."""
    x = float(x)
    if x == 0:
        return "$0$"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    mant = f"{m:.{sig}f}".rstrip("0").rstrip(".")
    if e == 0:
        return f"${mant}$"
    return rf"${mant}\times 10^{{{e}}}$"


# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------


def do_exp01():
    d = load("exp01_marginal_selfsim")
    if not d:
        return
    c = d["config"]
    mac("simPaths", si(c["n_paths"]))
    mac("simJumps", si(c["n_jumps"]))
    mac("simTratio", f"{c['t_grid'][-1] / c['t_grid'][0]:.0f}")

    conv = pd.DataFrame(d["convergence"])
    mac("convMaxBiasSE", f"{conv['bias_in_se'].abs().max():.1f}")
    mac("convBoundAtChosen",
        sci(float(conv.loc[conv.n_jumps == c['n_jumps'], 'analytic_bound'].iloc[0])))
    mac("convMinKSp", f"{conv['ks_p'].min():.2f}")

    r = pd.DataFrame(d["runs"])
    mac("marginalMinKSp", f"{r[['ks_p_1', 'ks_p_2']].values.min():.3f}")
    mac("marginalMaxMeanErr",
        f"{np.abs(r['mean_1'] - r['mean_exact']).max():.4f}")
    mac("nMarginalTests", f"{2 * len(r)}")

    rows = []
    for a, g in r.groupby("alpha"):
        rows.append(dict(alpha=a,
                         corr_lo=g["corr"].min(), corr_hi=g["corr"].max(),
                         atom_lo=g["atom_prob"].min(), atom_hi=g["atom_prob"].max(),
                         se=g["atom_se"].mean()))
    ss = pd.DataFrame(d["self_similarity"])
    mac("selfsimMinProjP", f"{ss['proj_p_min'].min():.3f}")

    lines = [r"\begin{tabular}{@{}cccccc@{}}", r"\toprule",
             r"$\alpha$ & \multicolumn{2}{c}{$\mathrm{corr}(H_1/t,H_2/t)$} & "
             r"\multicolumn{2}{c}{$\Pr[L_1(t)=L_2(t)]$} & two-sample $p$ \\",
             r" & min & max & min & max & (joint) \\", r"\colrule"]
    for row, sp in zip(rows, ss.itertuples()):
        lines.append(f"{row['alpha']:.1f} & {row['corr_lo']:.4f} & {row['corr_hi']:.4f} & "
                     f"{row['atom_lo']:.4f} & {row['atom_hi']:.4f} & {sp.proj_p_min:.3f} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_selfsim.tex").write_text("\n".join(lines))


def do_exp02():
    d = load("exp02_atom")
    if not d:
        return
    s = pd.DataFrame(d["loading_sweep"])
    mac("atomNPaths", si(d["config"]["n_paths"]))
    nz = s[s["a"] > 0]
    mac("atomMaxAbsZ", f"{nz['z'].abs().max():.2f}")
    mac("atomAtOne", f"{float(s.loc[s.a == 1, 'mc'].iloc[0]):.5f}")
    mac("atomAtOneSE", f"{float(s.loc[s.a == 1, 'mc_se'].iloc[0]):.5f}")
    mac("atomAtOneTheory", f"{float(s.loc[s.a == 1, 'theory'].iloc[0]):.5f}")
    h = d["horizon_sweep"]
    mac("atomHorizSpread", f"{h['spread']:.4f}")
    mac("atomHorizPooled", f"{h['pooled']:.4f}")
    mac("atomHorizChisq", f"{h['chi2']:.2f}")
    mac("atomHorizDf", f"{h['df']}")
    mac("atomHorizRatio", f"{h['ratio']:.0f}")
    q = pd.DataFrame(d["quadrature_convergence"])
    mac("atomQuadFinest", f"{q['pi'].iloc[-1]:.5f}")
    mac("atomQuadDrift", f"{abs(q['pi'].iloc[-1] - q['pi'].iloc[-2]):.5f}")

    lines = [r"\begin{tabular}{@{}cccccr@{}}", r"\toprule",
             r"$a$ & simulation & s.e. & Eq.~(\ref{eq:atomformula}) & difference & $z$ \\",
             r"\colrule"]
    for t in s.itertuples():
        z = "---" if t.a == 0 else f"{t.z:+.2f}"
        lines.append(f"{t.a:g} & {t.mc:.5f} & {t.mc_se:.5f} & {t.theory:.5f} & "
                     f"{t.diff:+.5f} & {z} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_atom.tex").write_text("\n".join(lines))


def do_exp03():
    d = load("exp03_potential")
    if not d:
        return
    s = d["cell_summary"]
    mac("potOffMedian", f"{s['off_diagonal']['median']:.3f}")
    mac("potOffPlo", f"{s['off_diagonal']['p05']:.3f}")
    mac("potOffPhi", f"{s['off_diagonal']['p95']:.3f}")
    mac("potOffMAD", f"{100 * s['off_diagonal']['mean_abs_dev']:.1f}")
    mac("potDiagBoxMedian", f"{s['diagonal_box']['median']:.3f}")
    mac("potDiagBoxLo", f"{s['diagonal_box']['lo']:.3f}")
    mac("potDiagBoxHi", f"{s['diagonal_box']['hi']:.3f}")
    mac("potDiagSplitMedian", f"{s['diagonal_split']['median']:.3f}")
    mac("potDiagSplitLo", f"{s['diagonal_split']['lo']:.3f}")
    mac("potDiagSplitHi", f"{s['diagonal_split']['hi']:.3f}")
    mac("potNCells", f"{len(d['cells'])}")
    mac("potHomogMaxErr", sci(max(h['rel_err'] for h in d['homogeneity'])))
    ls = d["log_singularity"]
    mac("logSingIncrMean", f"{np.mean(ls['increments']):.4f}")
    mac("logSingIncrSd", f"{np.std(ls['increments']):.4f}")
    mac("logSingNDecades", f"{len(ls['increments'])}")
    mac("logSingFirst", f"{ls['values'][0]:.4f}")
    mac("logSingLast", f"{ls['values'][-1]:.4f}")


def do_exp04():
    d = load("exp04_evolution")
    if not d:
        return
    sb = d["size_bias_constant"]
    mac("sizeBiasZ", f"{max(abs(sb['z1']), abs(sb['z2'])):.2f}")
    mac("sizeBiasMean", f"{sb['mean_s1']:.5f}")
    k = pd.DataFrame(d["kummer"])
    mac("kummerMaxRel", sci(k['rel_hyp_vs_quad'].max()))
    mac("kummerMaxZ", f"{k['z'].abs().max():.2f}")
    s = d["summary"]
    mac("localRatioLo", f"{s['local_ratio_min']:.4f}")
    mac("localRatioHi", f"{s['local_ratio_max']:.4f}")
    mac("localMaxZ", f"{s['max_local_z']:.2f}")
    mac("tensorRatioLo", f"{s['tensor_ratio_min']:.3f}")
    mac("tensorRatioHi", f"{s['tensor_ratio_max']:.3f}")

    e = pd.DataFrame(d["evolution"])
    lines = [r"\begin{tabular}{@{}ccrrcrc@{}}", r"\toprule",
             r"$\kappa_1$ & $\kappa_2$ & $M'(t)$ & size-biased & ratio & "
             r"tensorized & ratio \\", r"\colrule"]
    for t in e.itertuples():
        lines.append(f"{t.kappa1:g} & {t.kappa2:g} & {t.lhs:+.5f} & {t.rhs:+.5f} & "
                     f"{t.local_ratio:.4f} & {t.rhs_tensor:+.5f} & "
                     f"{t.tensor_ratio:.3f} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_evolution.tex").write_text("\n".join(lines))


def do_exp05():
    d = load("exp05_correlation")
    if not d:
        return
    sw = d["sweep"]
    mac("sweepN", si(sw["n_combinations"]))
    for k, v in sw["shares"].items():
        mac("share" + k.capitalize(), f"{v:.1f}")
    mac("slopeRuleAcc", f"{sw['slope_rule_accuracy_pct']:.1f}")
    mac("sweepNdeltas", f"{len(d['config']['deltas'])}")
    mac("sweepDeltaLo", f"{min(d['config']['deltas']):g}")
    mac("sweepDeltaHi", f"{max(d['config']['deltas']):g}")

    lines = [r"\begin{tabular}{@{}lr@{}}", r"\toprule",
             r"Term-structure shape & Share of cells (\%) \\", r"\colrule"]
    for k in ("rising", "falling", "hump", "dip", "flat", "other"):
        if k in sw["shares"]:
            lines.append(f"{k.capitalize()} & {sw['shares'][k]:.1f} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_sweep.tex").write_text("\n".join(lines))


def do_exp06():
    d = load("exp06_rho_exact")
    if not d:
        return
    cm = pd.DataFrame(d["clock_mean"])
    mac("clockMeanMaxZ", f"{cm['z'].abs().max():.2f}")
    b = d["brownian_summary"]
    mac("rhoBrownMaxZ", f"{b['max_abs_z']:.2f}")
    mac("rhoBrownSpread", f"{b['max_spread_over_delta']:.5f}")
    c = d["config"]
    mac("rhoDeltaRatio", f"{max(c['deltas']) / min(c['deltas']):.0f}")
    mac("rhoNCases", f"{len(set(r['case'] for r in d['brownian']))}")
    o = d["ou_summary"]
    mac("rhoLinSmallKt", f"{o['min_ratio_small_kt']:.3f}")
    mac("rhoLinLargeKt", f"{o['max_ratio_large_kt']:.3f}")
    mac("rhoKtSmall", f"{o['kt_small']:g}")
    mac("rhoKtLarge", f"{o['kt_large']:g}")

    br = pd.DataFrame(d["brownian"])
    lines = [r"\begin{tabular}{@{}crrrr@{}}", r"\toprule",
             r"Case & $\Delta$ & simulated $\rho$ & s.e. & Eq.~(\ref{eq:rhoflat}) \\",
             r"\colrule"]
    for t in br.itertuples():
        lines.append(f"{t.case + 1} & {t.delta:g} & {t.empirical:.5f} & "
                     f"{t.se:.5f} & {t.closed_form:.5f} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_rho.tex").write_text("\n".join(lines))

    lin = pd.DataFrame(d["ou_linearization"])
    piv = lin.pivot_table(index="kappa_t", columns="delta", values="ratio")
    cols = list(piv.columns)
    lines = [r"\begin{tabular}{@{}c" + "r" * len(cols) + r"@{}}", r"\toprule",
             r"$\kappa t$ & " +
             " & ".join(rf"$\Delta={c:g}$" for c in cols) + r" \\", r"\colrule"]
    for kt, row in piv.iterrows():
        lines.append(f"{kt:g} & " + " & ".join(f"{row[c]:.3f}" for c in cols) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_oulin.tex").write_text("\n".join(lines))


def do_exp12():
    d = load("exp12_joint_staleness")
    if not d:
        return
    rows = pd.DataFrame(d["binance"]["rows"] + d["hose"]["rows"])
    mac("jsStratumCrypto", f"{d['config']['stratum_s_crypto'] / 60:.0f}")
    mac("jsStratumHose", f"{d['config']['stratum_s_hose'] / 60:.0f}")
    mac("jsNboot", si(d["config"]["n_boot"]))
    for mkt, tag in (("binance", "Cry"), ("hose", "Hos")):
        sub = rows[rows.market == mkt].sort_values("bin_s")
        r0 = sub.iloc[0]
        mac(f"js{tag}Bin", f"{r0.bin_s:g}")
        mac(f"js{tag}Pairs", si(r0.n_pairs))
        mac(f"js{tag}Act", f"{r0.mean_activity:.3f}")
        mac(f"js{tag}Crude", f"{r0.or_crude_median:.2f}")
        mac(f"js{tag}MH", f"{r0.or_mh_median:.2f}")
        mac(f"js{tag}MHlo", f"{r0.or_mh_q25:.2f}")
        mac(f"js{tag}MHhi", f"{r0.or_mh_q75:.2f}")
        mac(f"js{tag}Above", f"{100 * r0.frac_above_one:.0f}")
        mac(f"js{tag}Sig", f"{100 * r0.frac_sig_above_one:.0f}")

    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Market & bin & pairs & activity & \multicolumn{2}{c}{median odds ratio} "
             r"& $>1$ & CI$>1$ \\",
             r" & & & & crude & M--H & (\%) & (\%) \\", r"\colrule"]
    for t in rows.itertuples():
        lines.append(
            f"{'Binance' if t.market=='binance' else 'HOSE'} & {t.bin_s:g}\\,s & "
            f"{si(t.n_pairs)} & {t.mean_activity:.3f} & {t.or_crude_median:.2f} & "
            f"{t.or_mh_median:.2f} & {100*t.frac_above_one:.0f} & "
            f"{100*t.frac_sig_above_one:.0f} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_jointstale.tex").write_text("\n".join(lines))


def do_exp13():
    d = load("exp13_loading_benchmark")
    if not d:
        return
    rows = pd.DataFrame(d["implied_or"])
    tg = d["config"]["targets"]
    col = f"or_at_{tg[0]:.3f}"
    null = float(rows.loc[rows.a == 0, col].iloc[0])
    mac("benchNull", f"{null:.2f}")
    allnull = [float(rows.loc[rows.a == 0, f"or_at_{t:.3f}"].iloc[0]) for t in set(tg)]
    mac("benchNullLo", f"{min(allnull):.2f}")
    mac("benchNullHi", f"{max(allnull):.2f}")
    mac("benchAtOne", f"{float(rows.loc[rows.a == 1, col].iloc[0]):.2f}")
    mac("benchAtFour", f"{float(rows.loc[rows.a == 4, col].iloc[0]):.2f}")
    mac("benchPaths", si(d["config"]["n_paths"]))

    lines = [r"\begin{tabular}{@{}crrr@{}}", r"\toprule",
             r"loading $a$ & \multicolumn{3}{c}{model M--H odds ratio at activity} \\",
             r" & " + " & ".join(f"{t:.3f}" for t in tg) + r" \\", r"\colrule"]
    for _, t in rows.iterrows():
        vals = " & ".join(f"{t[f'or_at_{x:.3f}']:.2f}" for x in tg)
        lines.append(f"{t['a']:g} & {vals} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_bench.tex").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Empirics
# ---------------------------------------------------------------------------


def _series_summary(df, series_list):
    out = []
    for s in series_list:
        v = df[df.series == s]["hill_plateau"].dropna()
        if len(v) == 0:
            continue
        out.append(dict(series=s, n=len(v), median=v.median(),
                        frac_below=float((v < 1).mean())))
    return pd.DataFrame(out)


def do_crypto():
    p = RESULTS / "crypto_durations.csv"
    d = load("exp10_crypto_durations")
    if not p.exists() or not d:
        return
    df = pd.read_csv(p)
    o = df[df.series == "order"]
    mac("cryptoNsym", f"{o['symbol'].nunique()}")
    mac("cryptoVolLo", si(o["qvol_24h"].min()))
    mac("cryptoVolHi", si(o["qvol_24h"].max()))
    mac("cryptoVolDecades",
        f"{np.log10(o['qvol_24h'].max() / o['qvol_24h'].min()):.0f}")
    mac("cryptoTotalOrders", si(o["n"].sum()))
    mac("cryptoTotalFills", si(df[df.series == "fill"]["n"].sum()))
    mac("cryptoFillRatioLo", f"{o['fills_per_order'].min():.2f}")
    mac("cryptoFillRatioHi", f"{o['fills_per_order'].max():.2f}")

    labels = {"fill": "fill", "order": "order", "W0.1": "Wa", "W1": "Wb",
              "W5": "Wc", "W30": "Wd", "deseas": "deseas"}
    summ = _series_summary(df, list(labels))
    for t in summ.itertuples():
        key = labels[t.series]
        mac(f"cryptoAlpha{key.capitalize()}Med", f"{t.median:.2f}")
        mac(f"cryptoAlpha{key.capitalize()}Frac", f"{100 * t.frac_below:.0f}")

    # the decisive count: plausible power law AND alpha < 1
    surv = {}
    for s in ("fill", "order", "deseas"):
        sub = df[(df.series == s) & df.csn_p.notna()]
        surv[s] = int(((sub.csn_alpha < 1) & (sub.csn_p >= 0.10)).sum())
        mac(f"crypto{s.capitalize()}Survivors", str(surv[s]))
        mac(f"crypto{s.capitalize()}Tested", str(len(sub)))
        mac(f"crypto{s.capitalize()}CsnMedian", f"{sub.csn_alpha.median():.2f}")
        mac(f"crypto{s.capitalize()}CsnMin", f"{sub.csn_alpha.min():.2f}")
    mac("cryptoSurvivorsTotal", str(sum(surv.values())))

    # is it the liquid pairs that burst?
    from scipy.stats import pearsonr
    lv = np.log10(o["qvol_24h"].values)
    pr = pearsonr(lv, o["fills_per_order"].values)
    mac("cryptoBurstVolCorr", f"{pr[0]:+.3f}")
    mac("cryptoBurstVolP", "<0.001" if pr[1] < 1e-3 else f"{pr[1]:.3f}")
    zf = df[df.series == "fill"].set_index("symbol")["zero_share"]
    zz = zf.reindex(o["symbol"]).values
    pz = pearsonr(lv, zz)
    mac("cryptoZeroVolCorr", f"{pz[0]:+.3f}")
    mac("cryptoZeroVolP", "<0.001" if pz[1] < 1e-3 else f"{pz[1]:.3f}")
    mac("cryptoZeroShareLo", f"{100 * np.nanmin(zz):.0f}")
    mac("cryptoZeroShareHi", f"{100 * np.nanmax(zz):.0f}")
    mac("cryptoZeroShareMed", f"{100 * np.nanmedian(zz):.0f}")

    ds = df[df.series == "deseas"]
    mac("cryptoDiurnalMed", f"{ds['diurnal_range'].median():.1f}")
    mac("cryptoDiurnalHi", f"{ds['diurnal_range'].max():.0f}")
    rm = df.pivot_table(index="symbol", columns="series", values="rm_ratio")
    mac("cryptoRMrawLo", f"{rm['order'].min():.2f}")
    mac("cryptoRMrawHi", f"{rm['order'].max():.2f}")
    mac("cryptoRMadjLo", f"{rm['deseas'].min():.2f}")
    mac("cryptoRMadjHi", f"{rm['deseas'].max():.2f}")

    cs = d["cross_section"]
    for s in ("fill", "order", "deseas"):
        if s in cs:
            mac(f"cryptoCorr{s.capitalize()}",
                f"{cs[s]['corr_loggap_alpha']:+.3f}")
            mac(f"cryptoCorrP{s.capitalize()}", f"{cs[s]['p_loggap']:.3f}")

    # per-symbol table
    piv = df.pivot_table(index="symbol", columns="series", values="hill_plateau")
    meta = o.set_index("symbol")[["qvol_24h", "n", "median_gap_s",
                                  "fills_per_order"]]
    csn = df[df.series == "order"].set_index("symbol")[["csn_alpha", "csn_p"]]
    tab = meta.join(piv[["fill", "order", "deseas"]]).join(csn)
    tab = tab.sort_values("qvol_24h", ascending=False)
    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r"Pair & 24h volume & orders & median & fills & "
             r"\multicolumn{3}{c}{Hill $\hat\alpha$} & CSN \\",
             r" & (USDT) & & gap (s) & /order & fill & order & adj. & $p$ \\",
             r"\colrule"]
    for sym, t in tab.iterrows():
        f = lambda v, n=2: "---" if pd.isna(v) else f"{v:.{n}f}"
        lines.append(
            f"{esc(sym.replace('USDT',''))} & {si(t.qvol_24h)} & {si(t['n'])} & "
            f"{f(t.median_gap_s, 3)} & {f(t.fills_per_order)} & {f(t.fill)} & "
            f"{f(t.order)} & {f(t.deseas)} & {f(t.csn_p)} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_crypto.tex").write_text("\n".join(lines))

    # event-definition summary
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"Event definition & median $\hat\alpha$ & share $\hat\alpha<1$ (\%) "
             r"& pairs \\", r"\colrule"]
    pretty = {"fill": "individual fills", "order": "orders (aggregated fills)",
              "W0.1": r"orders merged within $0.1$\,s",
              "W1": r"orders merged within $1$\,s",
              "W5": r"orders merged within $5$\,s",
              "deseas": "orders, diurnally adjusted"}
    for t in summ.itertuples():
        if t.series in pretty:
            lines.append(f"{pretty[t.series]} & {t.median:.2f} & "
                         f"{100 * t.frac_below:.0f} & {t.n} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_eventdef.tex").write_text("\n".join(lines))


def do_hose():
    p = RESULTS / "hose_durations.csv"
    d = load("exp11_hose_durations")
    if not p.exists() or not d:
        return
    df = pd.read_csv(p)
    s = df[df.series == "second"]
    mac("hoseNsym", f"{s['symbol'].nunique()}")
    mac("hoseTotalTicks", si(s["n_ticks"].sum()))
    mac("hoseTieLo", f"{100 * s['tie_share'].min():.0f}")
    mac("hoseTieHi", f"{100 * s['tie_share'].max():.0f}")
    mac("hoseGapLo", f"{s['median_gap_s'].min():.0f}")
    mac("hoseGapHi", f"{s['median_gap_s'].max():.0f}")
    cs = d["cross_section"]
    for k in ("print", "second", "deseas"):
        if k in cs:
            c = cs[k]
            mac(f"hose{k.capitalize()}Med", f"{c['alpha_median']:.2f}")
            mac(f"hose{k.capitalize()}Lo", f"{c['alpha_min']:.2f}")
            mac(f"hose{k.capitalize()}Hi", f"{c['alpha_max']:.2f}")
            mac(f"hose{k.capitalize()}Frac", f"{100 * c['frac_below_one']:.0f}")
            mac(f"hose{k.capitalize()}Corr", f"{c['corr_loggap_alpha']:+.3f}")
            mac(f"hose{k.capitalize()}CorrP", f"{c['p_loggap']:.3f}")
            mac(f"hose{k.capitalize()}N", f"{c['n_symbols']}")
    surv = df[(df.series == "second") & df.csn_p.notna()]
    mac("hoseSurvivors", str(int(((surv.csn_alpha < 1) & (surv.csn_p >= 0.10)).sum())))
    mac("hoseTested", str(len(surv)))

    tab = df[df.series == "second"].set_index("symbol")
    piv = df.pivot_table(index="symbol", columns="series", values="hill_plateau")
    tab = tab[["n_ticks", "tie_share", "median_gap_s", "rm_ratio", "csn_p"]] \
        .join(piv[["print", "second", "deseas"]])
    tab = tab.sort_values("median_gap_s")
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"Symbol & prints & ties & median & \multicolumn{3}{c}{Hill $\hat\alpha$} "
             r"& CSN \\",
             r" & & (\%) & gap (s) & print & second & adj. & $p$ \\", r"\colrule"]
    for sym, t in tab.iterrows():
        f = lambda v, n=2: "---" if pd.isna(v) else f"{v:.{n}f}"
        lines.append(f"{esc(sym)} & {si(t.n_ticks)} & {100*t.tie_share:.0f} & "
                     f"{f(t.median_gap_s, 1)} & {f(t['print'])} & {f(t.second)} & "
                     f"{f(t.deseas)} & {f(t.csn_p)} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_hose.tex").write_text("\n".join(lines))


def do_exp14():
    d = load("exp14_async_epps")
    if not d:
        return
    fc = d["formula_check"]
    G = pd.DataFrame(fc["G"])
    E = pd.DataFrame(fc["eta"])
    ts = pd.DataFrame(d["term_structure"]["rows"])
    idx = pd.DataFrame(d["other_indices"]["rows"])
    cp = pd.DataFrame(d["finite_mean"]["rows"])
    st = d["other_indices"]["stress"]

    mac("asyncNPathsHalf", si(fc["n_paths"]))
    mac("asyncMaxZ", f"{max(G['z'].abs().max(), E['z'].abs().max()):.2f}")
    e0 = E[E.a == 0].iloc[0]
    e1 = E[E.a == 1].iloc[0]
    mac("asyncEtaInfIndep", f"{e0['theory']:.4f}")
    mac("asyncEtaInfIndepMC", f"{e0['mc']:.4f}")
    mac("asyncEtaInfOne", f"{e1['theory']:.4f}")
    mac("asyncEtaInfOneMC", f"{e1['mc']:.4f}")
    mac("asyncEtaInfOneSE", f"{e1['se']:.4f}")
    mac("asyncEtaInfOneZ", f"{e1['z']:+.2f}")

    t1 = ts[(ts.a == 1)].sort_values("x")
    mac("asyncTermEtaSmallX", f"{t1['eta'].iloc[0]:.3f}")
    mac("asyncTermEtaLargeX", f"{t1['eta'].iloc[-1]:.3f}")
    mac("asyncTermBothLargeX", f"{t1['both_trade'].iloc[-1]:.3f}")
    mac("asyncTermIndepLargeX", f"{ts[(ts.a == 0)].sort_values('x')['eta'].iloc[-1]:.3f}")

    lo_hi = idx[idx.a == 1]
    mac("asyncEtaInfAlphaLo", f"{lo_hi['eta_mc'].min():.3f}")
    mac("asyncEtaInfAlphaHi", f"{lo_hi['eta_mc'].max():.3f}")
    mac("asyncAlphaLo", f"{min(idx.alpha):g}")
    mac("asyncAlphaHi", f"{max(idx.alpha):g}")
    mac("asyncIdxIndepMaxZ", f"{idx[idx.a == 0]['z'].abs().max():.2f}")
    mac("asyncIdxOkMin", f"{idx['ok_frac'].min():.5f}")
    mac("asyncIdxTruncMax", sci(idx['trunc_mass'].max()))
    mac("asyncStressRaw", f"{st['raw_eta']:.4f}")
    mac("asyncStressComp", f"{st['comp_eta']:.4f}")

    mac("asyncFiniteEtaSmall", f"{cp['eta'].iloc[0]:.3f}")
    mac("asyncFiniteEtaMax", f"{cp['eta'].iloc[-1]:.4f}")
    mac("asyncFiniteNPaths", si(d["finite_mean"]["n_paths"]))

    lines = [r"\begin{tabular}{@{}cccccr@{}}", r"\toprule",
             r"$a$ & $\eta_\infty$ theory & simulation & s.e. & difference & $z$ \\",
             r"\colrule"]
    for t in E.itertuples():
        lines.append(f"{t.a:g} & {t.theory:.4f} & {t.mc:.4f} & {t.se:.4f} & "
                     f"{t.diff:+.4f} & {t.z:+.2f} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_async.tex").write_text("\n".join(lines))


def do_exp15():
    d = load("exp15_epps_empirical")
    if not d:
        return
    cry, hos, age = d["crypto"], d["hose"], d["hose_ageing"]
    S = {"cry": {s["delta"]: s for s in cry["summary"]},
         "hos": {s["delta"]: s for s in hos["summary"]}}
    sh = cry["shape"]
    pct = lambda x: f"{100 * x:.0f}\\%"                          # noqa: E731

    mac("eppsCeiling", f"{d['ceiling']:.3f}")
    mac("eppsCryNPairs", si(len(cry["pairs"])))
    mac("eppsHosNPairs", si(len(hos["pairs"])))
    mac("eppsCryEtaOneS", f"{S['cry'][1]['eta_median']:.3f}")
    mac("eppsCryEtaOneMin", f"{S['cry'][60]['eta_median']:.3f}")
    mac("eppsCryEtaFiveMin", f"{S['cry'][300]['eta_median']:.3f}")
    mac("eppsCryModelOneMin", f"{S['cry'][60]['model']['2.0']:.3f}")
    mac("eppsCryModelZeroOneMin", f"{S['cry'][60]['model']['0.0']:.3f}")
    mac("eppsCryModelTwelveHOneMin", f"{S['cry'][60]['model_12h']['2.0']:.3f}")
    mac("eppsCryShareAboveCeilOneMin", pct(S["cry"][60]["share_above_ceiling"]))
    mac("eppsHosEtaTenS", f"{S['hos'][10]['eta_median']:.3f}")
    mac("eppsHosEtaOneMin", f"{S['hos'][60]['eta_median']:.3f}")
    mac("eppsHosEtaFiveMin", f"{S['hos'][300]['eta_median']:.3f}")
    mac("eppsHosModelOneMin", f"{S['hos'][60]['model']['2.0']:.3f}")
    mac("eppsHosModelZeroOneMin", f"{S['hos'][60]['model']['0.0']:.3f}")
    mac("eppsHosShareAboveCeilOneMin", pct(S["hos"][60]["share_above_ceiling"]))
    mac("eppsShapeNPairs", si(sh["n_pairs"]))
    syms = {x for pr in sh["pairs"] for x in (pr if isinstance(pr, (list, tuple)) else pr.split("-"))}
    mac("eppsShapeNSymbols", si(len(syms)))
    ties = [v["tie_share"] for v in d["data_notes"]["hose"].values()]
    mac("eppsTieShareHos", pct(float(np.median(ties))))
    mac("eppsShapeSpearman", f"{sh['spearman']:.2f}")
    mac("eppsShapeSpearmanAll", f"{sh['spearman_all_pairs']:.2f}")
    mac("eppsShapeRatioOneS", f"{sh['ratio_median']['1']:.2f}")
    mac("eppsShapeRatioTenS", f"{sh['ratio_median']['10']:.2f}")
    mac("eppsShapeRatioOneMin", f"{sh['ratio_median']['60']:.2f}")
    mac("eppsAgeDiffThirtyS", f"{age['30']['diff_median']:+.3f}")
    mac("eppsAgeSignP", sci(age["30"]["sign_p"]))
    mac("eppsAgeModelDiffThirtyS", f"{age['30']['model_a1_diff']:+.3f}")
    mac("eppsHosShareAboveCeilTenMin", pct(S["hos"][600]["share_above_ceiling"]))
    mac("eppsCryShareAboveCeilHalfHour", pct(S["cry"][1800]["share_above_ceiling"]))
    mac("eppsAgeEarlyThirtyS", f"{age['30']['eta_early_median']:.3f}")
    mac("eppsAgeLateThirtyS", f"{age['30']['eta_late_median']:.3f}")
    mac("eppsAgeNPos", str(age['30']['n_positive']))
    mac("eppsAgeNNeg", str(age['30']['n_nonzero'] - age['30']['n_positive']))
    rel_d = [1 - age[k]['eta_late_median'] / age[k]['eta_early_median'] for k in ('10', '30', '60')]
    rel_m = [1 - age[k]['model_a1_late'] / age[k]['model_a1_early'] for k in ('10', '30', '60')]
    mac("eppsAgeRelDataLo", pct(min(rel_d)))
    mac("eppsAgeRelDataHi", pct(max(rel_d)))
    mac("eppsAgeRelModelLo", pct(min(rel_m)))
    mac("eppsAgeRelModelHi", pct(max(rel_m)))
    mac("eppsAgeModelEarlyThirtyS", f"{age['30']['model_a1_early']:.3f}")
    mac("eppsAgeModelLateThirtyS", f"{age['30']['model_a1_late']:.3f}")
    mac("eppsCryEtaHalfHour", f"{S['cry'][1800]['eta_median']:.3f}")
    mac("eppsHosEtaTenMin", f"{S['hos'][600]['eta_median']:.3f}")
    mac("eppsCryModelHalfHour", f"{S['cry'][1800]['model']['2.0']:.3f}")
    mac("eppsHosModelTenMin", f"{S['hos'][600]['model']['2.0']:.3f}")

    def cell(s):
        return (f"{s['eta_median']:.3f} [{s['eta_q25']:.3f}, {s['eta_q75']:.3f}] & "
                f"{s['model']['0.0']:.3f} & {s['model']['2.0']:.3f} & "
                f"{s['n_int_median']:.0f}")

    lines = [r"\begin{tabular}{@{}rcccc@{}}", r"\toprule",
             r"$\Delta$ (s) & median $\hat\eta$ [IQR] & model $a=0$ & model $a=2$ & $K$ \\",
             r"\colrule",
             rf"\multicolumn{{5}}{{@{{}}l}}{{Binance, {len(cry['pairs'])} pairs}} \\"]
    for s in cry["summary"]:
        lines.append(f"{s['delta']} & {cell(s)} \\\\")
    lines += [r"\colrule",
              rf"\multicolumn{{5}}{{@{{}}l}}{{HOSE, {len(hos['pairs'])} pairs}} \\"]
    for s in hos["summary"]:
        lines.append(f"{s['delta']} & {cell(s)} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_eppsdata.tex").write_text("\n".join(lines) + "\n")


def do_exp16():
    d = load("exp16_epps_pathwise")
    if not d or "cross_section" not in d:
        return
    R = d["cross_section"]["results"]
    tab, n_mk = {}, set()
    for r in R:
        n_mk.add(r["n_markets"])
        for g in r["grids"]:
            tab.setdefault((r["alpha"], r["a"]), {})[(r["market"], g["delta"])] = g["tail_count"]
    assert len(n_mk) == 1
    n_mk = n_mk.pop()
    cols = [("crypto", 60), ("crypto", 300), ("crypto", 1800),
            ("hose", 30), ("hose", 60), ("hose", 300), ("hose", 600)]
    mins = {k: min(v[c] for c in cols) for k, v in tab.items()}
    mac("eppsCsMarkets", si(n_mk))
    mac("eppsCsNConfigs", si(len(tab)))
    both = {k: max(min(v[c] for c in cols if c[0] == mk) for mk in ("crypto", "hose"))
            for k, v in tab.items()}
    mac("eppsCsNTight", si(sum(m <= 2 for m in both.values())))
    mac("eppsCsMinPct", f"{100 * (1 - max(both.values()) / n_mk):.0f}\\%")
    mac("eppsCsMinHalfFive", si(mins[(0.5, 5.0)]))
    mac("eppsCsMinNineFive", si(mins[(0.9, 5.0)]))
    mac("eppsCsNineTwoCryOneMin", si(tab[(0.9, 2.0)][("crypto", 60)]))
    mac("eppsCsNineTwoCryHalfHour", si(tab[(0.9, 2.0)][("crypto", 1800)]))
    mac("eppsCsNineTwoHosThirtyS", si(tab[(0.9, 2.0)][("hose", 30)]))
    mac("eppsCsNineTwoHosTenMin", si(tab[(0.9, 2.0)][("hose", 600)]))
    mac("eppsPairHalfOneHosTenMinP", f"{[g for c in d['configs'] if c['alpha'] == 0.5 and c['a'] == 1.0 for g in c['grids'] if g['market'] == 'hose' and g['delta'] == 600][0]['data']['tail_prob_ge_obs_median']:.2f}")

    lines = [r"\begin{tabular}{@{}cc" + "r" * len(cols) + r"@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{Binance, $\Delta$ (s)} & \multicolumn{4}{c}{HOSE, $\Delta$ (s)} \\",
             r"$\alpha$ & $a$ & " + " & ".join(str(c[1]) for c in cols) + r" \\", r"\colrule"]
    for (al, a) in sorted(tab):
        lines.append(f"{al:g} & {a:g} & " + " & ".join(str(tab[(al, a)][c]) for c in cols) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    (PAPER / "tab_eppscs.tex").write_text("\n".join(lines) + "\n")


def main():
    for f in (do_exp01, do_exp02, do_exp03, do_exp04, do_exp05, do_exp06,
              do_exp12, do_exp13, do_exp14, do_exp15, do_exp16,
              do_crypto, do_hose):
        try:
            f()
        except Exception as exc:                                   # noqa: BLE001
            print(f"[skip] {f.__name__}: {type(exc).__name__}: {exc}")
    lines = ["% Auto-generated by experiments/make_tables.py -- do not edit.",
             "% Every numeric result in the manuscript comes from here.", ""]
    for k in sorted(MACROS):
        lines.append(rf"\newcommand{{\{k}}}{{{MACROS[k]}}}")
    (PAPER / "results_macros.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(MACROS)} macros to paper/results_macros.tex")
    for f in sorted(PAPER.glob("tab_*.tex")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
