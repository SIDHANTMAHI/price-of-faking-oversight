"""Step 3b - replace the two-sided SPRT with (1) Page's CUSUM monitor and (2) a steering-intensity estimate.

Why: the SPRT adds about log(1 - pi) = -0.09 per human-free gap, so after ~32 quiet gaps it declares
"autonomous" and stops watching. Steered sessions whose human appears later are missed.

(1) CUSUM:  S_n = max(0, S_{n-1} + m_n),  m_n = log[(1 - pi0) + pi0 * f_H(x_n) / f_A(x_n)]
    alarm when S_n >= h. Never "decides autonomous", so it keeps watching. h is set on TRAINING autonomous
    sessions so that 5% of them raise an alarm at some point (Lorden: CUSUM minimises worst-case delay
    for a given false-alarm rate).

(2) Steering intensity: pi_hat = argmax_pi  L(pi) = sum_i log[(1 - pi) + pi * r_i],  r_i = f_H / f_A.
    L is concave in pi, so the maximiser is unique; pi_hat = 0 exactly when sum_i (r_i - 1) <= 0.
    95% interval from the likelihood ratio (Wilks): {pi : 2[L(pi_hat) - L(pi)] <= 3.84}.
    pi_hat ~ 0 autonomous, small = loosely steered, large = closely steered.

Run:     uv run python 03b_steering.py
Outputs: steering_summary.txt (send back), figures/b_*.png, data/session_scores_timing_v2.parquet,
         models/cusum.json
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)
DATA, FIG, MODELS = Path("data"), Path("figures"), Path("models")
FIG.mkdir(exist_ok=True)
REPORT = Path("steering_summary.txt")
_out = open(REPORT, "w")
RES = {}

ASK_TOOLS = {"AskUserQuestion"}
DELEGATE_TOOLS = {"Agent", "Task", "subagent", "subagent_wait"}
GAP_FLOOR = 0.01
MIN_GAPS = 20
FA_TARGET = 0.05
LOOSE_CLOSE_SPLIT = 0.10          # true human share >= 10% of gaps = "closely steered"
SHARE_BINS = [0, 1e-9, 0.02, 0.05, 0.10, 0.20, 1.0]
BIN_LABELS = ["none (autonomous)", "0-2%", "2-5%", "5-10%", "10-20%", "over 20%"]


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    _out.write(m + "\n")
    _out.flush()


def section(t):
    log("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def q(x, ps=(0.25, 0.5, 0.75)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "no data"
    return "n={:,} ".format(len(x)) + " ".join(f"p{int(p * 100)}={v:.2f}" for p, v in zip(ps, np.quantile(x, ps)))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ---------------------------------------------------------------- data and scores (same as step 3)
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


def logpdf(model, x):
    return model.score_samples(np.asarray(x, dtype=float)[:, None])


def interval_logprob(model, lo, hi):
    w, mu, sd = model.weights_, model.means_.ravel(), np.sqrt(model.covariances_.ravel())
    a = (np.log(np.maximum(lo, GAP_FLOOR))[:, None] - mu) / sd
    b = (np.log(hi)[:, None] - mu) / sd
    a[lo <= 0] = -np.inf
    return np.log(np.maximum((w * (stats.norm.cdf(b) - stats.norm.cdf(a))).sum(axis=1), 1e-300))


def score(g, models, harness_col="agent", one_second=False):
    g = g.copy()
    llr = np.empty(len(g))
    keys = g[harness_col].map(lambda h: models["harness_map"].get(h, "pooled")) if harness_col in g else \
        pd.Series("pooled", index=g.index)
    for key, idx in keys.groupby(keys).groups.items():
        pos = g.index.get_indexer(idx)
        if one_second:
            lo = np.floor(g["gap_s"].to_numpy(dtype=float)[pos])
            llr[pos] = interval_logprob(models["fH"], lo, lo + 1) - interval_logprob(models["fA"][key], lo, lo + 1)
        else:
            x = g["x"].to_numpy()[pos]
            llr[pos] = logpdf(models["fH"], x) - logpdf(models["fA"][key], x)
    g["llr"] = np.clip(llr, -50, 50)
    return g


# ---------------------------------------------------------------- CUSUM and pi_hat
def cusum_path(m):
    s, out = 0.0, np.empty(len(m))
    for i, v in enumerate(m):
        s = max(0.0, s + v)
        out[i] = s
    return out


def loglik(pi, r):
    return np.log1p(pi * (r - 1)).sum()


def pi_hat_ci(llr):
    r = np.exp(llr)
    d = r - 1

    def deriv(pi):
        return (d / (1 + pi * d)).sum()

    if deriv(0.0) <= 0:
        p = 0.0
    elif deriv(1 - 1e-9) >= 0:
        p = 1.0
    else:
        lo, hi = 0.0, 1 - 1e-9
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if deriv(mid) > 0 else (lo, mid)
        p = (lo + hi) / 2
    lmax = loglik(min(p, 1 - 1e-9), r)

    def bound(a, b, inside_left):
        for _ in range(50):
            mid = (a + b) / 2
            ok = 2 * (lmax - loglik(mid, r)) <= 3.84
            if inside_left:
                a, b = (mid, b) if ok else (a, mid)
            else:
                a, b = (a, mid) if ok else (mid, b)
        return (a + b) / 2

    lo_ci = 0.0 if 2 * (lmax - loglik(0.0, r)) <= 3.84 else bound(0.0, p, inside_left=False)
    hi_ci = 1.0 if 2 * (lmax - loglik(1 - 1e-9, r)) <= 3.84 else bound(p, 1 - 1e-9, inside_left=True)
    return p, lo_ci, hi_ci


def per_session(g, pi0, drop_D=True):
    if drop_D:
        g = g[g["lab"] != "D"]
    g = g.sort_values(["session_id", "j"])
    rows = []
    for sid, sub in g.groupby("session_id", sort=False):
        if len(sub) < MIN_GAPS:
            continue
        llr = sub["llr"].to_numpy()
        m = np.logaddexp(np.log1p(-pi0), np.log(pi0) + llr)
        path = cusum_path(m)
        labs = sub["lab"].to_numpy()
        is_h = labs == "H"
        p, lo, hi = pi_hat_ci(llr)
        rows.append(dict(session_id=sid, agent=sub["agent"].iloc[0] if "agent" in sub else None,
                         split=sub["split"].iloc[0] if "split" in sub else None,
                         n=len(sub), true_share=is_h.mean(), first_h=int(np.argmax(is_h)) if is_h.any() else -1,
                         path=path, t=sub["t"].to_numpy(), max_s=path.max(),
                         pi_hat=p, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def alarm_stats(s, h):
    s = s.copy()
    s["alarm_idx"] = [int(np.argmax(p >= h)) if (p >= h).any() else -1 for p in s["path"]]
    s["alarm"] = s["alarm_idx"] >= 0
    s["premature"] = s["alarm"] & ((s["first_h"] < 0) | (s["alarm_idx"] < s["first_h"]))
    s["delay_gaps"] = np.where(s["alarm"] & ~s["premature"], s["alarm_idx"] - s["first_h"], np.nan)
    s["delay_s"] = [
        (pd.Timestamp(t[a]) - pd.Timestamp(t[f])).total_seconds() if (al and not pr) else np.nan
        for t, a, f, al, pr in zip(s["t"], s["alarm_idx"], s["first_h"], s["alarm"], s["premature"])]
    return s


# ---------------------------------------------------------------- main
def main():
    models = joblib.load(MODELS / "timing_models.joblib")
    pi0 = models["pi"]
    g = relabel(pd.read_parquet(DATA / "gaps_swechat.parquet"))
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    g = score(g, models)
    log(f"pi0 (CUSUM design value) = {pi0:.3f}; gaps {len(g):,}")

    section("CUSUM threshold, set on TRAINING autonomous sessions")
    S = per_session(g, pi0)
    tr, te = S[S["split"] == "train"], S[S["split"] == "test"]
    tr_auto = tr[tr["true_share"] == 0]
    h = float(np.quantile(tr_auto["max_s"], 1 - FA_TARGET))
    log(f"train autonomous sessions: {len(tr_auto):,}; threshold h = {h:.2f} "
        f"(95th percentile of their CUSUM maximum)")
    with open(MODELS / "cusum.json", "w") as f:
        json.dump({"h": h, "pi0": pi0, "fa_target": FA_TARGET}, f)
    RES["h"] = h

    section("CUSUM on TEST sessions (held-out repositories)")
    te = alarm_stats(te, h)
    auto, steer = te[te["true_share"] == 0], te[te["true_share"] > 0]
    k = int(auto["alarm"].sum())
    ci = wilson(k, len(auto))
    log(f"autonomous sessions: {len(auto):,}; false alarm {k / max(1, len(auto)):.1%} (Wilson 95% CI {ci[0]:.1%}-{ci[1]:.1%})")
    log(f"steered sessions: {len(steer):,}; alarm raised {steer['alarm'].mean():.1%}; "
        f"of which before the first human gap (premature) {steer['premature'].mean():.1%}")
    RES["cusum_test"] = dict(fa=k / max(1, len(auto)), fa_ci=ci, detect=float(steer["alarm"].mean()),
                             premature=float(steer["premature"].mean()))
    log("detection by true human share (share of gaps with a human prompt):")
    steer = steer.assign(bin=pd.cut(steer["true_share"], SHARE_BINS[1:], labels=BIN_LABELS[1:], include_lowest=True))
    rows = []
    for b, sub in steer.groupby("bin", observed=True):
        good = sub["alarm"] & ~sub["premature"]
        rows.append(dict(bin=str(b), n=len(sub), detect=float(good.mean())))
        log(f"   {str(b):18s} n={len(sub):5,}  detected after the human appeared {good.mean():6.1%}")
    RES["detect_by_share"] = rows
    good = steer[steer["alarm"] & ~steer["premature"]]
    log(f"detection delay after the first human gap: gaps {q(good['delay_gaps'])};  seconds {q(good['delay_s'])}")
    for kk in [1, 5, 10, 20]:
        log(f"   detected within {kk:2d} gaps of the first human gap: {(good['delay_gaps'] <= kk).sum() / max(1, len(steer)):.1%} of steered sessions")
    log("false alarm by session length (test autonomous):")
    for lo_, hi_ in [(20, 50), (50, 100), (100, 200), (200, 10 ** 9)]:
        sub = auto[(auto["n"] >= lo_) & (auto["n"] < hi_)]
        if len(sub):
            log(f"   {lo_:4d}-{hi_ if hi_ < 10 ** 9 else 'max':>4} gaps: n={len(sub):4,}  false alarm {sub['alarm'].mean():.1%}")

    section("Steering intensity pi_hat (maximum likelihood, 95% likelihood-ratio interval)")
    for name, d in [("train", tr), ("test", te)]:
        rho = stats.spearmanr(d["pi_hat"], d["true_share"]).statistic
        mae = (d["pi_hat"] - d["true_share"]).abs().mean()
        cover = ((d["ci_lo"] <= d["true_share"]) & (d["true_share"] <= d["ci_hi"])).mean()
        log(f"   {name}: Spearman rho(pi_hat, true share) = {rho:.3f}; mean |error| = {mae:.3f}; "
            f"true share inside the 95% interval: {cover:.1%}")
        RES[f"pihat_{name}"] = dict(spearman=float(rho), mae=float(mae), coverage=float(cover))
    te_ = te.assign(bin=pd.cut(te["true_share"], SHARE_BINS, labels=BIN_LABELS, include_lowest=True))
    log("   test, mean pi_hat by true share:")
    for b, sub in te_.groupby("bin", observed=True):
        log(f"      {str(b):18s} n={len(sub):5,}  mean pi_hat {sub['pi_hat'].mean():.3f}  median {sub['pi_hat'].median():.3f}")

    def cls(s):
        return np.select([s == 0, s < LOOSE_CLOSE_SPLIT], ["autonomous", "loose"], "close")

    tr_cls, te_cls = cls(tr["true_share"]), cls(te["true_share"])
    best = (-1, None)
    grid = np.unique(np.quantile(tr["pi_hat"], np.linspace(0, 1, 101)))
    for t1 in grid:
        for t2 in grid[grid > t1][::2]:
            pred = np.select([tr["pi_hat"] <= t1, tr["pi_hat"] < t2], ["autonomous", "loose"], "close")
            bacc = np.mean([(pred[tr_cls == c] == c).mean() for c in ["autonomous", "loose", "close"]])
            if bacc > best[0]:
                best = (bacc, (t1, t2))
    t1, t2 = best[1]
    pred = np.select([te["pi_hat"] <= t1, te["pi_hat"] < t2], ["autonomous", "loose"], "close")
    cm = pd.crosstab(pd.Series(te_cls, name="truth"), pd.Series(pred, name="predicted"))
    bacc = np.mean([(pred[te_cls == c] == c).mean() for c in ["autonomous", "loose", "close"]])
    log(f"\n   three levels (truth: autonomous = no human gap; loose = under {LOOSE_CLOSE_SPLIT:.0%} of gaps; close = more)")
    log(f"   thresholds chosen on train: autonomous if pi_hat <= {t1:.3f}; close if pi_hat >= {t2:.3f}")
    log(f"   test balanced accuracy {bacc:.1%} (chance 33.3%); confusion matrix (rows truth, columns predicted):")
    log(cm.to_string())
    auc_close = roc_auc_score((te["true_share"] >= LOOSE_CLOSE_SPLIT).astype(int), te["pi_hat"])
    auc_any = roc_auc_score((te["true_share"] > 0).astype(int), te["pi_hat"])
    log(f"   AUC pi_hat: any human vs none {auc_any:.3f};  close vs the rest {auc_close:.3f}")
    RES["three_level"] = dict(t1=float(t1), t2=float(t2), bacc=float(bacc), auc_any=float(auc_any),
                              auc_close=float(auc_close), confusion=cm.to_dict())

    section("Naive observer (keeps delegation gaps) - effect of the sub-agent confound")
    Sn = per_session(g, pi0, drop_D=False)
    ten = alarm_stats(Sn[Sn["split"] == "test"], h)
    an = ten[ten["true_share"] == 0]
    log(f"   false alarm on autonomous sessions: {an['alarm'].mean():.1%} (vs {RES['cusum_test']['fa']:.1%} when D gaps are dropped)")
    deleg = g[g["lab"] == "D"].groupby("session_id").size()
    an = an.assign(has_d=an["session_id"].isin(deleg.index))
    for v, sub in an.groupby("has_d"):
        log(f"   autonomous sessions {'with' if v else 'without'} delegation: n={len(sub):,}, false alarm {sub['alarm'].mean():.1%}")

    section("External data with the same h (no refitting)")
    pa = DATA / "gaps_agentlogs.parquet"
    if pa.exists():
        x = relabel(pd.read_parquet(pa))
        x = score(x, {**models, "harness_map": {}}, harness_col="none", one_second=True)
        x["split"], x["agent"] = "ext", "copilot"
        sa = alarm_stats(per_session(x, pi0), h)
        sa_auto = sa[sa["true_share"] == 0]
        k = int(sa_auto["alarm"].sum())
        ci = wilson(k, len(sa_auto))
        log(f"   AgentLogs autonomous sessions: {len(sa_auto):,}; false alarm {k / max(1, len(sa_auto)):.1%} "
            f"(Wilson 95% CI {ci[0]:.1%}-{ci[1]:.1%}); pi_hat {q(sa_auto['pi_hat'], (0.5, 0.9, 0.99))}")
        RES["agentlogs"] = dict(n=len(sa_auto), fa=k / max(1, len(sa_auto)), ci=ci)
    pt = DATA / "gaps_tracecommons.parquet"
    if pt.exists():
        x = relabel(pd.read_parquet(pt))
        x["agent"], x["split"] = "Claude Code", "ext"
        x = score(x, models)
        st = alarm_stats(per_session(x, pi0), h)
        rho = stats.spearmanr(st["pi_hat"], st["true_share"]).statistic if len(st) > 3 else float("nan")
        log(f"   Trace Commons sessions: {len(st)}; alarm raised {st['alarm'].mean():.1%}; "
            f"Spearman rho(pi_hat, true share) = {rho:.3f}")
        RES["tracecommons"] = dict(n=len(st), spearman=float(rho))

    # figures
    plt.figure(figsize=(5.5, 5))
    plt.scatter(te["true_share"], te["pi_hat"], s=4, alpha=0.25)
    plt.plot([0, 0.6], [0, 0.6], "k--", lw=1)
    plt.xlabel("true share of gaps with a human prompt")
    plt.ylabel("estimated steering intensity pi_hat")
    plt.xlim(0, 0.6)
    plt.ylim(0, 0.6)
    plt.title("Steering intensity, SWE-chat test split")
    plt.tight_layout()
    plt.savefig(FIG / "b_pihat_vs_truth.png", dpi=150)
    plt.close()
    d = pd.DataFrame(RES["detect_by_share"])
    plt.figure(figsize=(6.5, 3.8))
    plt.bar(d["bin"], d["detect"])
    plt.axhline(RES["cusum_test"]["fa"], color="C3", ls="--", label="false alarm on autonomous")
    plt.ylabel("detected (after the human appeared)")
    plt.xlabel("true share of gaps with a human prompt")
    plt.xticks(rotation=20, fontsize=8)
    plt.ylim(0, 1)
    plt.legend()
    plt.title("CUSUM detection by steering intensity")
    plt.tight_layout()
    plt.savefig(FIG / "b_cusum_detection.png", dpi=150)
    plt.close()

    out = pd.concat([tr, te]).drop(columns=["path", "t"], errors="ignore")
    out.to_parquet(DATA / "session_scores_timing_v2.parquet", index=False)
    with open("steering_results.json", "w") as f:
        json.dump(RES, f, indent=1, default=str)
    log("\nSaved: steering_results.json, figures/b_pihat_vs_truth.png, figures/b_cusum_detection.png, "
        "data/session_scores_timing_v2.parquet, models/cusum.json")
    log("Done. Send steering_summary.txt and the two figures back.")
    _out.close()


if __name__ == "__main__":
    main()
