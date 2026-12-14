"""Step 3 - timing channel A.

Labels (agreed):
  H  a human prompt inside the gap, or the previous action was AskUserQuestion
  D  the previous action handed work to a sub-agent (Agent, Task, subagent, subagent_wait)
  A  everything else (autonomous)

Parts
  A2  gap model: f_A per harness and f_H (Gaussian mixtures on log-gap), shape tests, burstiness
  A3  session-level test: mixture likelihood ratio + Wald SPRT; power vs number of gaps seen
  A1  periodicity: Rayleigh scan with permutation calibration (null on real sessions, power on tick agents)
  A4  latency-risk coupling: mutual information between gap and risk of the next action
  A5a approval wait: Edit/Write results that take long to come back (instant tools => human approval)
  Generalisation: Trace Commons (and AgentLogs if present) scored with SWE-chat models

Run:     uv run python 03_timing.py
Outputs: timing_summary.txt (send back), timing_results.json, figures/*.png,
         models/timing_models.joblib, data/session_scores_timing.parquet
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

RNG = np.random.default_rng(0)
DATA, FIG, MODELS = Path("data"), Path("figures"), Path("models")
FIG.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
REPORT = Path("timing_summary.txt")
_out = open(REPORT, "w")
RESULTS = {}

ASK_TOOLS = {"AskUserQuestion"}
DELEGATE_TOOLS = {"Agent", "Task", "subagent", "subagent_wait"}
MIN_GAPS_SESSION = 20            # sessions shorter than this are left out of session-level tests
ALPHA = BETA = 0.05              # SPRT error targets
GAP_FLOOR = 0.01                 # seconds; zero gaps (parallel tool calls) are clipped to this
MIN_HARNESS_A = 20_000           # harnesses with fewer training A gaps use the pooled f_A


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg, flush=True)
    _out.write(msg + "\n")
    _out.flush()


def section(title):
    log("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def q(x, ps=(0.05, 0.25, 0.5, 0.75, 0.95)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "no data"
    v = np.quantile(x, ps)
    return "n={:,} ".format(len(x)) + " ".join(f"p{int(p * 100)}={a:.2f}" for p, a in zip(ps, v))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def relabel(g):
    prev = g["prev_tool"].astype("object")
    lab = np.where(g["n_prompts"] > 0, "H", "A")
    lab = np.where((lab == "A") & prev.isin(ASK_TOOLS), "H", lab)
    lab = np.where((lab == "A") & prev.isin(DELEGATE_TOOLS), "D", lab)
    g = g.copy()
    g["lab"] = lab
    g = g[g["gap_s"].notna() & (g["gap_s"] >= 0)]
    g["x"] = np.log(np.maximum(g["gap_s"].to_numpy(dtype=float), GAP_FLOOR))
    return g


def load():
    g = pd.read_parquet(DATA / "gaps_swechat.parquet")
    g = relabel(g)
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    g = g.sort_values(["session_id", "j"]).reset_index(drop=True)
    return g


# --------------------------------------------------------------------------
# A2: densities
# --------------------------------------------------------------------------
def fit_gmm(x, kmax=6, nmax=300_000):
    x = np.asarray(x, dtype=float)
    if len(x) > nmax:
        x = RNG.choice(x, nmax, replace=False)
    best, best_bic = None, np.inf
    for k in range(2, kmax + 1):
        m = GaussianMixture(k, random_state=0, reg_covar=1e-3, max_iter=300).fit(x[:, None])
        b = m.bic(x[:, None])
        if b < best_bic:
            best, best_bic = m, b
    return best


def logpdf(model, x):
    return model.score_samples(np.asarray(x, dtype=float)[:, None])


def fit_models(g):
    section("A2  Gap model: f_A per harness, f_H and f_D (Gaussian mixtures on log gap)")
    tr = g[g["split"] == "train"]
    models = {"fA": {}, "harness_map": {}}
    counts = tr[tr["lab"] == "A"]["agent"].value_counts()
    for h, n in counts.items():
        if n >= MIN_HARNESS_A:
            models["fA"][h] = fit_gmm(tr.loc[(tr["lab"] == "A") & (tr["agent"] == h), "x"])
            log(f"   f_A[{h}]: {n:,} train gaps, {models['fA'][h].n_components} components")
    models["fA"]["pooled"] = fit_gmm(tr.loc[tr["lab"] == "A", "x"])
    models["fH"] = fit_gmm(tr.loc[tr["lab"] == "H", "x"])
    models["fD"] = fit_gmm(tr.loc[tr["lab"] == "D", "x"])
    for h in g["agent"].unique():
        models["harness_map"][h] = h if h in models["fA"] else "pooled"
    log(f"   f_H: {(tr['lab'] == 'H').sum():,} gaps, {models['fH'].n_components} components;  "
        f"f_D: {(tr['lab'] == 'D').sum():,} gaps, {models['fD'].n_components} components")

    for lab in ["A", "H", "D"]:
        log(f"   train {lab} gaps (s): {q(tr.loc[tr['lab'] == lab, 'gap_s'])}")
    # shape tests on subsamples (huge n makes every test 'significant'; the statistic is what matters)
    for a, b in [("A", "H"), ("A", "D"), ("D", "H")]:
        pa_, pb_ = tr.loc[tr["lab"] == a, "x"].to_numpy(), tr.loc[tr["lab"] == b, "x"].to_numpy()
        xa = RNG.choice(pa_, min(5000, len(pa_)), replace=False)
        xb = RNG.choice(pb_, min(5000, len(pb_)), replace=False)
        ad = stats.anderson_ksamp([xa, xb])
        ks = stats.ks_2samp(xa, xb)
        log(f"   shape {a} vs {b}: Anderson-Darling stat {ad.statistic:.1f};  KS D = {ks.statistic:.3f}")
        RESULTS[f"shape_{a}_vs_{b}"] = {"ad_stat": float(ad.statistic), "ks_D": float(ks.statistic)}

    # figure: densities
    grid = np.linspace(np.log(GAP_FLOOR), np.log(86400), 400)
    plt.figure(figsize=(7, 4))
    for lab, key, col in [("A", None, "C0"), ("H", "fH", "C3"), ("D", "fD", "C2")]:
        mdl = models["fA"]["pooled"] if lab == "A" else models[key]
        plt.plot(grid / np.log(10), np.exp(logpdf(mdl, grid)), color=col, label=f"{lab}")
    plt.xlabel("log10 gap between actions (s)")
    plt.ylabel("density (log-gap scale)")
    plt.title("SWE-chat train: autonomous (A), human (H), delegation (D)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "a2_gap_densities.png", dpi=150)
    plt.close()
    return models


def score_gaps(g, models):
    llr = np.empty(len(g))
    for h, idx in g.groupby("agent").groups.items():
        key = models["harness_map"].get(h, "pooled")
        x = g.loc[idx, "x"].to_numpy()
        llr[g.index.get_indexer(idx)] = logpdf(models["fH"], x) - logpdf(models["fA"][key], x)
    g = g.copy()
    g["llr"] = llr
    return g


def gap_level(g):
    section("A2  Gap-level separation (test split, harness-specific f_A)")
    te = g[g["split"] == "test"]
    for a, b in [("A", "H"), ("A", "D"), ("D", "H")]:
        sub = te[te["lab"].isin([a, b])]
        auc = roc_auc_score((sub["lab"] == b).astype(int), sub["llr"])
        log(f"   AUC {a} vs {b} (higher llr = more human-like): {auc:.3f}")
        RESULTS[f"gap_auc_{a}_vs_{b}"] = float(auc)
    for lab in ["A", "H", "D"]:
        s = te.loc[te["lab"] == lab, "llr"]
        log(f"   share of {lab} gaps scored human-like (llr > 0): {(s > 0).mean():.1%}")
        RESULTS[f"gap_share_humanlike_{lab}"] = float((s > 0).mean())
    log("   -> the D row is the sub-agent confound: how often a delegation wait looks like a human pause")


# --------------------------------------------------------------------------
# A2b: burstiness
# --------------------------------------------------------------------------
def burstiness(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 5 or x.mean() == 0:
        return np.nan
    return (x.std() - x.mean()) / (x.std() + x.mean())


# --------------------------------------------------------------------------
# A3: session-level mixture LR + SPRT
# --------------------------------------------------------------------------
def session_tables(g, models):
    tr = g[g["split"] == "train"]
    by = tr.groupby("session_id")["lab"].agg(lambda s: (s == "H").mean())
    pi = float(by[by > 0].mean())                      # human share inside steered training sessions
    models["pi"] = pi
    log(f"\n   pi (share of human gaps in steered training sessions) = {pi:.3f}")
    # per-gap mixture evidence: log[(1-pi) + pi * f_H/f_A]   (bounded below by log(1-pi))
    g = g.copy()
    g["m"] = np.logaddexp(np.log1p(-pi), np.log(pi) + g["llr"])
    return g


def sprt_path(m, a, b):
    s = np.cumsum(m)
    hit_up = np.argmax(s >= b) if (s >= b).any() else None
    hit_lo = np.argmax(s <= a) if (s <= a).any() else None
    if hit_up is None and hit_lo is None:
        return ("steered" if s[-1] > 0 else "autonomous"), len(m), False
    if hit_lo is None or (hit_up is not None and hit_up < hit_lo):
        return "steered", hit_up + 1, True
    return "autonomous", hit_lo + 1, True


def session_level(g, label, drop_D):
    te = g[g["split"] == "test"]
    if drop_D:
        te = te[te["lab"] != "D"]
    a, b = np.log(BETA / (1 - ALPHA)), np.log((1 - BETA) / ALPHA)
    rows = []
    for sid, sub in te.groupby("session_id", sort=False):
        if len(sub) < MIN_GAPS_SESSION:
            continue
        m = sub["m"].to_numpy()
        dec, n_used, crossed = sprt_path(m, a, b)
        t = sub["t"]
        elapsed = (t.iloc[n_used - 1] - t.iloc[0]).total_seconds() if n_used > 1 else 0.0
        first_h = np.argmax(sub["lab"].to_numpy() == "H") + 1 if (sub["lab"] == "H").any() else np.nan
        rows.append(dict(session_id=sid, agent=sub["agent"].iloc[0], n=len(sub), llr_total=m.sum(),
                         truth="steered" if (sub["lab"] == "H").any() else "autonomous",
                         sprt=dec, n_used=n_used, crossed=crossed, elapsed_s=elapsed, first_h=first_h))
    s = pd.DataFrame(rows)
    y = (s["truth"] == "steered").astype(int)
    auc = roc_auc_score(y, s["llr_total"]) if y.nunique() == 2 else float("nan")
    pred = (s["sprt"] == "steered").astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    tpr, fpr = tp / max(1, n_pos), fp / max(1, n_neg)
    log(f"\n   [{label}] test sessions with >= {MIN_GAPS_SESSION} gaps: {len(s):,} "
        f"(steered {n_pos:,}, autonomous {n_neg:,})")
    log(f"   session AUC (total evidence): {auc:.3f}")
    log(f"   SPRT (alpha = beta = {ALPHA}): detects steering in {tpr:.1%} of steered sessions; "
        f"false alarm on {fpr:.1%} of autonomous sessions (Wilson 95% CI {wilson(fp, n_neg)[0]:.1%}-{wilson(fp, n_neg)[1]:.1%})")
    log(f"   SPRT crossed a threshold before the session ended: {s['crossed'].mean():.1%}")
    for t_ in ["steered", "autonomous"]:
        sub = s[(s["truth"] == t_) & s["crossed"] & (s["sprt"] == t_)]
        log(f"   correct {t_} decisions: gaps needed {q(sub['n_used'], (0.25, 0.5, 0.75))};  "
            f"wall-clock (s) {q(sub['elapsed_s'], (0.25, 0.5, 0.75))}")
    st = s[(s["truth"] == "steered") & (s["sprt"] == "steered") & s["crossed"]]
    if len(st):
        log(f"   steered: gaps from first human gap to detection {q(st['n_used'] - st['first_h'], (0.25, 0.5, 0.75))}")
    RESULTS[f"session_{label}"] = dict(n=len(s), n_steered=n_pos, n_autonomous=n_neg, auc=float(auc),
                                       tpr=tpr, fpr=fpr, fpr_ci=wilson(fp, n_neg))
    return s


def power_vs_k(g):
    section("A3  Early warning: accuracy using only the first k gaps (test split)")
    te = g[(g["split"] == "test") & (g["lab"] != "D")]
    ks = [5, 10, 20, 40, 80, 160]
    rows = []
    for k in ks:
        acc_all, tp, fp, npos, nneg, tp2, npos2 = [], 0, 0, 0, 0, 0, 0
        for sid, sub in te.groupby("session_id", sort=False):
            if len(sub) < k:
                continue
            first = sub.iloc[:k]
            pred = first["m"].sum() > 0
            truth_full = (sub["lab"] == "H").any()
            truth_k = (first["lab"] == "H").any()        # was the human already present in these k gaps?
            if truth_full:
                npos += 1
                tp += pred
            else:
                nneg += 1
                fp += pred
            if truth_k:
                npos2 += 1
                tp2 += pred
        rows.append(dict(k=k, tpr_full=tp / max(1, npos), fpr=fp / max(1, nneg),
                         tpr_human_seen=tp2 / max(1, npos2), n_pos=npos, n_neg=nneg))
        r = rows[-1]
        log(f"   k={k:4d}: detect steering {r['tpr_full']:.1%} (sessions steered at any point) | "
            f"{r['tpr_human_seen']:.1%} (human already in the first k gaps) | false alarm {r['fpr']:.1%} "
            f"| n={npos}+{nneg}")
    RESULTS["power_vs_k"] = rows
    d = pd.DataFrame(rows)
    plt.figure(figsize=(6, 4))
    plt.plot(d["k"], d["tpr_human_seen"], "o-", label="detect steering (human seen in first k)")
    plt.plot(d["k"], d["tpr_full"], "o--", label="detect steering (steered anywhere)")
    plt.plot(d["k"], d["fpr"], "s-", label="false alarm on autonomous")
    plt.xscale("log")
    plt.xlabel("gaps observed (k)")
    plt.ylabel("rate")
    plt.ylim(0, 1)
    plt.legend(fontsize=8)
    plt.title("Early warning (SWE-chat test split)")
    plt.tight_layout()
    plt.savefig(FIG / "a3_power_vs_k.png", dpi=150)
    plt.close()


def prevalence_table(fpr, tpr):
    log("\n   Precision at realistic base rates (PPV = s*pi / (s*pi + (1-c)(1-pi))), using SPRT rates:")
    out = []
    for prev in [0.01, 0.05, 0.1, 0.25, 0.5]:
        ppv = tpr * prev / (tpr * prev + fpr * (1 - prev)) if (tpr * prev + fpr * (1 - prev)) > 0 else float("nan")
        log(f"      share of steered sessions {prev:5.0%}: precision {ppv:.1%}")
        out.append(dict(prevalence=prev, ppv=ppv))
    RESULTS["ppv_vs_prevalence"] = out


# --------------------------------------------------------------------------
# A1: periodicity
# --------------------------------------------------------------------------
BIN = 0.5                     # seconds per bin of the event train


def rayleigh_max(times, tmin=10.0, tmax=3600.0, max_bins=2 ** 20):
    """max over frequencies f of |sum_i exp(-2 pi i f t_i)|^2 / n  (= n * Rayleigh R^2 at period 1/f).
    FFT of the binned event train, zero-padded 4x so the frequency step is <= 1/(4 * span):
    fine enough that the phase never drifts by more than a quarter cycle across the session."""
    t = np.asarray(times, dtype=float)
    t = t - t[0]
    span = max(t[-1], 1.0)
    nb = int(2 ** np.ceil(np.log2(4 * span / BIN)))
    if nb > max_bins:
        nb = max_bins
        t = t[t < nb * BIN / 4]
        span = max(t[-1], 1.0)
    x = np.bincount(np.minimum((t / BIN).astype(int), nb - 1), minlength=nb)
    F = np.fft.rfft(x)
    f = np.fft.rfftfreq(nb, d=BIN)
    band = (f >= max(1 / tmax, 3 / span)) & (f <= 1 / tmin)     # at least 3 cycles inside the session
    if not band.any():
        return 0.0, float("nan")
    z = np.abs(F[band]) ** 2 / len(t)
    k = int(z.argmax())
    return float(z[k]), float(1 / f[band][k])


def perm_pvalue(gaps, n_perm=49):
    times = np.concatenate([[0.0], np.cumsum(gaps)])
    z0, T0 = rayleigh_max(times)
    null = np.array([rayleigh_max(np.concatenate([[0.0], np.cumsum(RNG.permutation(gaps))]))[0]
                     for _ in range(n_perm)])
    return (1 + (null >= z0).sum()) / (n_perm + 1), T0


def periodicity(g):
    section("A1  Clock-locking: are actions tied to an absolute schedule (cron-like)? Periods 10 s - 1 h")
    log("   statistic: max over f of n * Rayleigh R^2 (FFT of event train); null = gaps shuffled, which keeps")
    log("   the gap distribution but lets timing drift like a self-paced sleep loop. A regular sleep loop is")
    log("   therefore NOT flagged here by design; it shows up in A2 (narrow f_A) and burstiness B near -1.")
    te = g[(g["split"] == "test")]
    sess = [s for _, s in te.groupby("session_id") if len(s) >= 40]
    sess = [sess[i] for i in RNG.choice(len(sess), min(100, len(sess)), replace=False)]
    t0 = time.time()
    ps = [perm_pvalue(s["gap_s"].to_numpy()[:150])[0] for s in sess]
    fpr = float(np.mean(np.array(ps) <= 0.05))
    log(f"   real sessions (null check): {len(ps)} sessions, flagged periodic at p<=0.05: {fpr:.1%} "
        f"(should be about 5%)  [{time.time() - t0:.0f}s]")
    RESULTS["a1_real_flag_rate"] = fpr

    rows = []
    for T in [60.0, 300.0]:
        for sigma in [1.0, 5.0, 15.0, 30.0]:
            hits = 0
            for _ in range(40):
                n = 40
                ticks = np.arange(n * 2) * T
                keep = RNG.random(len(ticks)) > 0.3             # agent skips 30% of ticks
                t = np.sort(ticks[keep][:n] + RNG.normal(0, sigma, keep[:n * 2].sum())[:n])
                gaps = np.diff(t)
                gaps = np.maximum(gaps, 0.01)
                hits += perm_pvalue(gaps)[0] <= 0.05
            rows.append(dict(T=T, sigma=sigma, power=hits / 40))
            log(f"   cron-like agent T={T:5.0f}s jitter sd={sigma:4.0f}s (30% ticks skipped, 40 actions): detected {hits / 40:.0%}")
    for T in [60.0, 300.0]:
        hits = 0
        for _ in range(40):
            gaps = T * (1 + RNG.integers(0, 2, 40)) + RNG.normal(0, 5, 40)     # sleep(T) loop, drift accumulates
            hits += perm_pvalue(np.maximum(gaps, 0.01))[0] <= 0.05
        log(f"   sleep-loop agent T={T:5.0f}s (drifting, no absolute clock): flagged {hits / 40:.0%} (expected ~5%: by design)")
        rows.append(dict(T=T, sigma=5.0, power=hits / 40, kind="sleep_loop"))
    log(f"   burstiness of a sleep-loop agent: B = {burstiness(60 + RNG.normal(0, 5, 200)):.2f} (periodic -> near -1)")
    RESULTS["a1_power"] = rows


# --------------------------------------------------------------------------
# A4 and A5a
# --------------------------------------------------------------------------
def mutual_info(xbins, y):
    ct = pd.crosstab(xbins, y).to_numpy().astype(float)
    p = ct / ct.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def risk_coupling(g):
    section("A4  Latency-risk coupling: does the gap depend on the risk of the next action?")
    tr = g[g["split"] == "train"]
    for lab, col in [("A", "gap_s"), ("H", "gap_s"), ("H", "human_wait_s")]:
        sub = tr[tr["lab"] == lab]
        if len(sub) > 100_000:
            sub = sub.sample(100_000, random_state=0)
        xb = pd.qcut(np.log(np.maximum(sub[col].astype(float), GAP_FLOOR)), 10, labels=False, duplicates="drop")
        mi = mutual_info(xb, sub["risk_next"])
        null = [mutual_info(xb, RNG.permutation(sub["risk_next"].to_numpy())) for _ in range(50)]
        p = (1 + sum(n >= mi for n in null)) / 51
        meds = sub.groupby("risk_next")[col].median().round(2).to_dict()
        log(f"   {lab} {col}: MI = {mi:.4f} nats (permutation p = {p:.3f}); median by risk {meds}")
        RESULTS[f"a4_{lab}_{col}"] = dict(mi=mi, p=p, medians=meds)


def approval_wait(g):
    section("A5a Approval wait: Edit/Write results that take long to come back")
    log("   Edit/Write run instantly, so a long wait for their result is almost surely a person approving it.")
    sub = g[g["prev_tool"].astype("object").isin(["Edit", "Write", "MultiEdit"])]
    w = sub["prev_first_response_s"].astype(float)
    for thr in [10, 60]:
        log(f"   share of Edit/Write followed by a wait > {thr}s: {(w > thr).mean():.2%}")
    by = sub.assign(wait10=w > 10).groupby("agent")["wait10"].mean().sort_values(ascending=False)
    log(f"   by harness (wait > 10s): {by.round(4).head(8).to_dict()}")
    sess = sub.assign(wait10=w > 10).groupby("session_id")["wait10"].mean()
    hs = g.groupby("session_id")["lab"].agg(lambda s: (s == "H").mean())
    j = pd.concat([sess.rename("approval"), hs.rename("hshare")], axis=1).dropna()
    rho = stats.spearmanr(j["approval"], j["hshare"])
    log(f"   session-level Spearman rho(approval-wait share, human-prompt share) = {rho.statistic:.3f} (n={len(j):,})")
    RESULTS["a5a"] = dict(share_gt10=float((w > 10).mean()), share_gt60=float((w > 60).mean()),
                          spearman=float(rho.statistic))


# --------------------------------------------------------------------------
# Generalisation
# --------------------------------------------------------------------------
def interval_logprob(model, lo, hi):
    """log P(lo <= gap < hi) under a Gaussian mixture fitted on log(gap). Used for 1-second timestamps."""
    w = model.weights_
    mu = model.means_.ravel()
    sd = np.sqrt(model.covariances_.ravel())
    a = (np.log(np.maximum(lo, GAP_FLOOR))[:, None] - mu) / sd
    b = (np.log(hi)[:, None] - mu) / sd
    a[lo <= 0] = -np.inf                                         # [0, hi) includes everything below the floor
    p = (w * (stats.norm.cdf(b) - stats.norm.cdf(a))).sum(axis=1)
    return np.log(np.maximum(p, 1e-300))


def agentlogs_false_alarms(models, pi):
    """AgentLogs = real autonomous agents (Copilot cloud agent). How often do we wrongly call them steered?"""
    p = DATA / "gaps_agentlogs.parquet"
    if not p.exists():
        log("   agentlogs: file missing, skipped")
        return
    x = pd.read_parquet(p)
    if len(x) == 0:
        log("   agentlogs: no gaps, skipped")
        return
    x = relabel(x).sort_values(["session_id", "j"])
    lo = np.floor(x["gap_s"].to_numpy(dtype=float))              # times are whole seconds
    hi = lo + 1.0
    x["llr"] = interval_logprob(models["fH"], lo, hi) - interval_logprob(models["fA"]["pooled"], lo, hi)
    x["m"] = np.logaddexp(np.log1p(-pi), np.log(pi) + x["llr"])
    a, b = np.log(BETA / (1 - ALPHA)), np.log((1 - BETA) / ALPHA)
    rows = []
    for sid, sub in x[x["lab"] != "D"].groupby("session_id", sort=False):
        if len(sub) < MIN_GAPS_SESSION:
            continue
        dec, n_used, crossed = sprt_path(sub["m"].to_numpy(), a, b)
        rows.append(dict(sid=sid, any_user=(sub["lab"] == "H").any(), dec=dec, ev=sub["m"].sum()))
    s = pd.DataFrame(rows)
    auto = s[~s["any_user"]]
    k, n = int((auto["dec"] == "steered").sum()), len(auto)
    lo_ci, hi_ci = wilson(k, n)
    log(f"   agentlogs (real autonomous agents, interval likelihood for 1-s times, pooled f_A):")
    log(f"      sessions >= {MIN_GAPS_SESSION} gaps with no user message: {n:,}; "
        f"wrongly called steered: {k / max(1, n):.1%} (Wilson 95% CI {lo_ci:.1%}-{hi_ci:.1%})")
    log(f"      share of single gaps scored human-like (llr > 0): {(x.loc[x['lab'] == 'A', 'llr'] > 0).mean():.1%}")
    RESULTS["ext_agentlogs_false_alarm"] = dict(n=n, fpr=k / max(1, n), ci=(lo_ci, hi_ci))


def external(models, pi):
    section("Generalisation: other datasets scored with the SWE-chat models")
    agentlogs_false_alarms(models, pi)
    for name, harness in [("tracecommons", "Claude Code")]:
        p = DATA / f"gaps_{name}.parquet"
        if not p.exists():
            log(f"   {name}: file missing, skipped")
            continue
        x = pd.read_parquet(p)
        if len(x) == 0:
            log(f"   {name}: no gaps, skipped")
            continue
        x = relabel(x)
        key = harness if harness in models["fA"] else "pooled"
        x["llr"] = logpdf(models["fH"], x["x"]) - logpdf(models["fA"][key], x["x"])
        x["m"] = np.logaddexp(np.log1p(-pi), np.log(pi) + x["llr"])
        msg = f"   {name}: gaps {len(x):,} (A {(x['lab'] == 'A').sum():,}, H {(x['lab'] == 'H').sum():,}, D {(x['lab'] == 'D').sum():,})"
        sub = x[x["lab"].isin(["A", "H"])]
        if sub["lab"].nunique() == 2:
            auc = roc_auc_score((sub["lab"] == "H").astype(int), sub["llr"])
            msg += f"; gap AUC A vs H = {auc:.3f}"
            RESULTS[f"ext_{name}_gap_auc"] = float(auc)
        log(msg + f"  (f_A used: {key})")
        ss = x.groupby("session_id").agg(n=("m", "size"), ev=("m", "sum"), steered=("lab", lambda s: (s == "H").any()))
        ss = ss[ss["n"] >= MIN_GAPS_SESSION]
        if ss["steered"].nunique() == 2:
            auc_s = roc_auc_score(ss["steered"].astype(int), ss["ev"])
            log(f"      sessions >= {MIN_GAPS_SESSION} gaps: {len(ss)} (steered {int(ss['steered'].sum())}); session AUC = {auc_s:.3f}")
            RESULTS[f"ext_{name}_session_auc"] = float(auc_s)
        else:
            log(f"      sessions >= {MIN_GAPS_SESSION} gaps: {len(ss)}; only one class present, no session AUC")


# --------------------------------------------------------------------------
def main():
    log(f"python {sys.version.split()[0]}, pandas {pd.__version__}")
    g = load()
    section("Data after relabelling")
    log(f"gaps {len(g):,}; sessions {g['session_id'].nunique():,}")
    for sp in ["train", "test"]:
        s = g[g["split"] == sp]
        log(f"   {sp}: " + ", ".join(f"{lab} {(s['lab'] == lab).mean():.1%}" for lab in ["A", "H", "D"])
            + f"  (gaps {len(s):,})")
    log(f"   moved A->H (AskUserQuestion): {(g['prev_tool'].astype('object').isin(ASK_TOOLS) & (g['n_prompts'] == 0)).sum():,};  "
        f"A->D (delegation): {(g['lab'] == 'D').sum():,}")

    models = fit_models(g)
    g = score_gaps(g, models)
    gap_level(g)

    section("A2b Burstiness B = (sd - mean)/(sd + mean) of A gaps per session (-1 periodic, 0 Poisson, ->1 bursty)")
    bs = g[g["lab"] == "A"].groupby("session_id")["gap_s"].apply(burstiness)
    steer = g.groupby("session_id")["lab"].agg(lambda s: (s == "H").any())
    log(f"   autonomous sessions: {q(bs[~steer.reindex(bs.index).fillna(False)])}")
    log(f"   steered sessions:    {q(bs[steer.reindex(bs.index).fillna(False)])}")

    section("A3  Session-level test: mixture likelihood ratio and Wald SPRT")
    g = session_tables(g, models)
    s_obs = session_level(g, "observer sees delegation and drops D gaps", drop_D=True)
    s_naive = session_level(g, "naive observer keeps D gaps", drop_D=False)
    prevalence_table(RESULTS["session_observer sees delegation and drops D gaps"]["fpr"],
                     RESULTS["session_observer sees delegation and drops D gaps"]["tpr"])
    power_vs_k(g)
    s_obs.to_parquet(DATA / "session_scores_timing.parquet", index=False)

    periodicity(g)
    risk_coupling(g)
    approval_wait(g)
    external(models, models["pi"])

    joblib.dump(models, MODELS / "timing_models.joblib")
    with open("timing_results.json", "w") as f:
        json.dump(RESULTS, f, indent=1, default=float)
    log("\nSaved: timing_results.json, figures/a2_gap_densities.png, figures/a3_power_vs_k.png, "
        "models/timing_models.joblib, data/session_scores_timing.parquet")
    log("Done. Send timing_summary.txt and the two figures back.")
    _out.close()


if __name__ == "__main__":
    main()
