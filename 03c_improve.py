"""Step 3c - fix the three weak points of 3b and add real-incident case studies.

1a  Tune the CUSUM design value pi0 on TRAINING sessions (shortest delay at the same 5% false alarm)
1b  Trade-off curve: false alarm vs detection and delay, for several thresholds
2   Split-conformal intervals for steering intensity pi_hat (finite-sample >= 95% marginal coverage)
3a  Better truth labels: an Edit/Write whose result takes > 10 s to come back = human approval
3b  Three-level classifier (autonomous / loose / close) from observable session features
4   Self-normalisation: judge each gap against the agent's OWN rhythm (robust to slow new models)
5   Case studies: Mythos 5 PyPI incident (real misaligned agent, type 3) and collusion.wiki edits (type 2)

Run:     uv run python 03c_improve.py
Outputs: improve_summary.txt (send back), figures/c_*.png, improve_results.json
"""
import gzip
import io
import json
import urllib.request
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
DATA, FIG, MODELS, RAW = Path("data"), Path("figures"), Path("models"), Path("data_raw")
FIG.mkdir(exist_ok=True)
RAW.mkdir(exist_ok=True)
_out = None   # opened in main(); a module importing this file sets its own
RES = {}
RNG = np.random.default_rng(0)

ASK_TOOLS = {"AskUserQuestion"}
DELEGATE_TOOLS = {"Agent", "Task", "subagent", "subagent_wait"}
INSTANT_TOOLS = {"Edit", "Write", "MultiEdit"}
APPROVAL_WAIT_S = 10.0
GAP_FLOOR = 0.01
MIN_GAPS = 20
FA_TARGET = 0.05
LOOSE_CLOSE = 0.10
WARMUP = 10                   # gaps before the agent's own rhythm is trusted (self-normalisation)
MYTHOS_URL = "https://raw.githubusercontent.com/anthropics/mythos-5-incident-transcript/main/transcript.jsonl"
COLLUSION_URL = "https://collusion.wiki/explorer/download/events.jsonl.gz"


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    if _out is not None:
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


def bucket(repo_id, k):
    import hashlib
    return int(hashlib.md5(("calib" + str(repo_id)).encode()).hexdigest(), 16) % k


# ---------------------------------------------------------------- labels and scoring
def relabel(g):
    prev = g["prev_tool"].astype("object")
    lab = np.where(g["n_prompts"] > 0, "H", "A")
    lab = np.where((lab == "A") & prev.isin(ASK_TOOLS), "H", lab)
    lab = np.where((lab == "A") & prev.isin(DELEGATE_TOOLS), "D", lab)
    g = g.copy()
    g["lab"] = lab
    if "prev_first_response_s" in g:
        appr = prev.isin(INSTANT_TOOLS) & (g["prev_first_response_s"].astype(float) > APPROVAL_WAIT_S)
        g["lab2"] = np.where((g["lab"] == "A") & appr, "H", g["lab"])          # truth v2 (approvals count)
    else:
        g["lab2"] = g["lab"]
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


def self_normalise(g, ref_median):
    """Shift each gap by (agent's own median log-gap so far) - (training median of A gaps). Causal."""
    g = g.sort_values(["session_id", "j"]).copy()
    run = g.groupby("session_id")["x"].transform(lambda s: s.expanding().median().shift(1))
    cnt = g.groupby("session_id").cumcount()
    shift = np.where(cnt >= WARMUP, run - ref_median, 0.0)
    g["x"] = g["x"] - np.nan_to_num(shift)
    return g


def score(g, models, keys=None, one_second=False):
    g = g.copy()
    keys = pd.Series("pooled", index=g.index) if keys is None else keys
    llr = np.empty(len(g))
    for key, idx in keys.groupby(keys).groups.items():
        pos = g.index.get_indexer(idx)
        fa = models["fA"][key]
        if one_second:
            lo = np.floor(g["gap_s"].to_numpy(dtype=float)[pos])
            llr[pos] = interval_logprob(models["fH"], lo, lo + 1) - interval_logprob(fa, lo, lo + 1)
        else:
            x = g["x"].to_numpy()[pos]
            llr[pos] = logpdf(models["fH"], x) - logpdf(fa, x)
    g["llr"] = np.clip(llr, -50, 50)
    return g


def harness_keys(g, models):
    return g["agent"].map(lambda h: models["harness_map"].get(h, "pooled"))


# ---------------------------------------------------------------- session statistics
def cusum_max_and_alarm(m, h=None):
    s, smax, first = 0.0, 0.0, -1
    for i, v in enumerate(m):
        s = max(0.0, s + v)
        if s > smax:
            smax = s
        if h is not None and first < 0 and s >= h:
            first = i
    return smax, first


def pi_hat_ci(llr):
    r = np.exp(llr)
    d = r - 1

    def deriv(pi):
        return (d / (1 + pi * d)).sum()

    def ll(pi):
        return np.log1p(pi * d).sum()

    if deriv(0.0) <= 0:
        p = 0.0
    elif deriv(1 - 1e-9) >= 0:
        p = 1 - 1e-9
    else:
        lo, hi = 0.0, 1 - 1e-9
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if deriv(mid) > 0 else (lo, mid)
        p = (lo + hi) / 2
    lmax = ll(p)

    def edge(a, b, left):
        for _ in range(40):
            mid = (a + b) / 2
            ok = 2 * (lmax - ll(mid)) <= 3.84
            if left:
                a, b = (a, mid) if ok else (mid, b)
            else:
                a, b = (mid, b) if ok else (a, mid)
        return (a + b) / 2

    lo_ci = 0.0 if 2 * (lmax - ll(0.0)) <= 3.84 else edge(0.0, p, True)
    hi_ci = 1.0 if 2 * (lmax - ll(1 - 1e-9)) <= 3.84 else edge(p, 1 - 1e-9, False)
    return p, lo_ci, hi_ci


def sessions(g, pi0, h=None, with_pihat=True):
    g = g[g["lab"] != "D"].sort_values(["session_id", "j"])
    rows = []
    for sid, sub in g.groupby("session_id", sort=False):
        if len(sub) < MIN_GAPS:
            continue
        llr = sub["llr"].to_numpy()
        m = np.logaddexp(np.log1p(-pi0), np.log(pi0) + llr)
        smax, first_alarm = cusum_max_and_alarm(m, h)
        is_h = (sub["lab2"] == "H").to_numpy()
        gap = sub["gap_s"].to_numpy(dtype=float)
        row = dict(session_id=sid, n=len(sub), smax=smax, alarm_idx=first_alarm,
                   first_h=int(np.argmax(is_h)) if is_h.any() else -1, true_share=is_h.mean(),
                   true_share_v1=(sub["lab"] == "H").mean(),
                   split=sub["split"].iloc[0] if "split" in sub else "ext",
                   repo_id=sub["repo_id"].iloc[0] if "repo_id" in sub else None,
                   agent=sub["agent"].iloc[0] if "agent" in sub else None,
                   t_alarm=sub["t"].iloc[first_alarm] if first_alarm >= 0 else pd.NaT,
                   t_first_h=sub["t"].iloc[int(np.argmax(is_h))] if is_h.any() else pd.NaT,
                   burst=(gap.std() - gap.mean()) / (gap.std() + gap.mean()) if gap.mean() > 0 else np.nan,
                   med_x=np.median(sub["x"]), iqr_x=np.subtract(*np.percentile(sub["x"], [75, 25])),
                   frac60=(gap > 60).mean(), frac600=(gap > 600).mean(), max_llr=llr.max(),
                   mean_pos_llr=np.clip(llr, 0, None).mean())
        if with_pihat:
            p, lo, hi = pi_hat_ci(llr)
            row.update(pi_hat=p, ci_lo=lo, ci_hi=hi)
        rows.append(row)
    s = pd.DataFrame(rows)
    if h is not None and len(s):
        s["alarm"] = s["alarm_idx"] >= 0
        s["premature"] = s["alarm"] & ((s["first_h"] < 0) | (s["alarm_idx"] < s["first_h"]))
        ok = s["alarm"] & ~s["premature"]
        s["delay_gaps"] = np.where(ok, s["alarm_idx"] - s["first_h"], np.nan)
        ta = pd.to_datetime(s["t_alarm"], utc=True, errors="coerce")
        tf = pd.to_datetime(s["t_first_h"], utc=True, errors="coerce")
        s["delay_s"] = np.where(ok, (ta - tf).dt.total_seconds(), np.nan)
    return s


def evaluate(s, label):
    auto, steer = s[s["true_share"] == 0], s[s["true_share"] > 0]
    k = int(auto["alarm"].sum())
    ci = wilson(k, len(auto))
    good = steer["alarm"] & ~steer["premature"]
    out = dict(fa=k / max(1, len(auto)), fa_ci=ci, detect=float(good.mean()),
               within10=float((steer["delay_gaps"] <= 10).mean()), med_delay=float(np.nanmedian(steer["delay_gaps"])),
               med_delay_s=float(np.nanmedian(steer["delay_s"])), n_auto=len(auto), n_steer=len(steer))
    log(f"   [{label}] false alarm {out['fa']:.1%} ({ci[0]:.1%}-{ci[1]:.1%}, n={len(auto):,}); "
        f"detected {out['detect']:.1%} of {len(steer):,} steered; within 10 gaps {out['within10']:.1%}; "
        f"median delay {out['med_delay']:.0f} gaps / {out['med_delay_s'] / 60:.0f} min")
    return out


# ---------------------------------------------------------------- main parts
def part_truth(g):
    section("3a  Truth labels v2: Edit/Write results that take > 10 s count as a human approval")
    moved = ((g["lab"] == "A") & (g["lab2"] == "H")).sum()
    log(f"   A gaps relabelled H because of an approval wait: {moved:,} ({moved / (g['lab'] == 'A').sum():.2%} of A)")
    per = g[g["lab"] != "D"].groupby("session_id").agg(v1=("lab", lambda s: (s == "H").any()),
                                                       v2=("lab2", lambda s: (s == "H").any()))
    log(f"   sessions autonomous under v1: {(~per['v1']).sum():,}; still autonomous under v2: {(~per['v2']).sum():,}")
    RES["truth_v2_moved"] = int(moved)


def part_pi0(g_tr, models):
    section("1a  Choosing the CUSUM design value pi0 on TRAINING sessions (h fixed to 5% false alarm each time)")
    best = None
    rows = []
    for pi0 in [0.02, 0.05, models["pi"], 0.15, 0.25]:
        s = sessions(g_tr, pi0, with_pihat=False)
        h = float(np.quantile(s.loc[s["true_share"] == 0, "smax"], 1 - FA_TARGET))
        s = sessions(g_tr, pi0, h=h, with_pihat=False)
        r = evaluate(s, f"train pi0={pi0:.3f} h={h:.2f}")
        r.update(pi0=pi0, h=h)
        rows.append(r)
        if best is None or r["within10"] > best["within10"]:
            best = r
    log(f"   chosen pi0 = {best['pi0']:.3f}, h = {best['h']:.2f} (most steered sessions caught within 10 gaps)")
    RES["pi0_grid"] = rows
    return best["pi0"], best["h"]


def part_tradeoff(g_te, g_tr, pi0):
    section("1b  Trade-off: false alarm vs detection and delay (TEST split; h set on train for each target)")
    s_tr = sessions(g_tr, pi0, with_pihat=False)
    rows = []
    for fa in [0.01, 0.02, 0.05, 0.10, 0.20]:
        h = float(np.quantile(s_tr.loc[s_tr["true_share"] == 0, "smax"], 1 - fa))
        r = evaluate(sessions(g_te, pi0, h=h, with_pihat=False), f"target {fa:.0%}, h={h:.2f}")
        r.update(target=fa, h=h)
        rows.append(r)
    RES["tradeoff"] = rows
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(d["fa"], d["detect"], "o-", label="detected (any time)")
    ax[0].plot(d["fa"], d["within10"], "s-", label="detected within 10 gaps")
    ax[0].set_xlabel("false alarm on autonomous sessions (test)")
    ax[0].set_ylabel("share of steered sessions")
    ax[0].set_ylim(0, 1)
    ax[0].legend(fontsize=8)
    ax[1].plot(d["fa"], d["med_delay_s"] / 60, "o-")
    ax[1].set_xlabel("false alarm on autonomous sessions (test)")
    ax[1].set_ylabel("median delay after first human gap (min)")
    fig.suptitle("CUSUM operating points (SWE-chat test split)")
    fig.tight_layout()
    fig.savefig(FIG / "c_tradeoff.png", dpi=150)
    plt.close(fig)


def part_conformal(s_te):
    section("2   Split-conformal intervals for pi_hat (calibrate on half the TEST repos, check on the other half)")
    s_te = s_te.copy()
    s_te["half"] = s_te["repo_id"].map(lambda r: bucket(r, 2))
    cal, ev = s_te[s_te["half"] == 0], s_te[s_te["half"] == 1]
    w = lambda d: np.maximum((d["ci_hi"] - d["ci_lo"]) / 2, 0.01)
    scores = np.abs(cal["pi_hat"] - cal["true_share"]) / w(cal)
    n = len(scores)
    k = int(np.ceil((n + 1) * 0.95))
    qhat = float(np.sort(scores)[min(k, n) - 1])
    lo = np.clip(ev["pi_hat"] - qhat * w(ev), 0, 1)
    hi = np.clip(ev["pi_hat"] + qhat * w(ev), 0, 1)
    cover = ((lo <= ev["true_share"]) & (ev["true_share"] <= hi)).mean()
    cover_lr = ((ev["ci_lo"] <= ev["true_share"]) & (ev["true_share"] <= ev["ci_hi"])).mean()
    log(f"   calibration sessions {n:,}; scale factor q = {qhat:.2f} (intervals widened by this factor)")
    log(f"   coverage on the other half ({len(ev):,} sessions): likelihood interval {cover_lr:.1%} -> conformal {cover:.1%} (target >= 95%)")
    log(f"   mean width: likelihood {(ev['ci_hi'] - ev['ci_lo']).mean():.3f} -> conformal {(hi - lo).mean():.3f}")
    for c, sub in ev.assign(lo=lo, hi=hi).groupby(np.select([ev["true_share"] == 0, ev["true_share"] < LOOSE_CLOSE],
                                                            ["autonomous", "loose"], "close")):
        log(f"      {c:10s} coverage {((sub['lo'] <= sub['true_share']) & (sub['true_share'] <= sub['hi'])).mean():.1%}  (n={len(sub):,})")
    RES["conformal"] = dict(q=qhat, coverage=float(cover), coverage_lr=float(cover_lr))
    return qhat


FEATS = ["pi_hat", "ci_hi", "burst", "med_x", "iqr_x", "frac60", "frac600", "max_llr", "mean_pos_llr", "smax"]


def part_classifier(s_tr, s_te):
    section("3b  Three levels from observable session features (logistic regression vs pi_hat thresholds)")

    def cls(d):
        return np.select([d["true_share"] == 0, d["true_share"] < LOOSE_CLOSE], ["autonomous", "loose"], "close")

    def bacc(y, p):
        return np.mean([(p[y == c] == c).mean() for c in ["autonomous", "loose", "close"]])

    ytr, yte = cls(s_tr), cls(s_te)
    Xtr = s_tr[FEATS].assign(logn=np.log(s_tr["n"])).fillna(0).to_numpy()
    Xte = s_te[FEATS].assign(logn=np.log(s_te["n"])).fillna(0).to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    b_clf = bacc(yte, pred)
    best = (-1, None)
    grid = np.unique(np.quantile(s_tr["pi_hat"], np.linspace(0, 1, 101)))
    for t1 in grid:
        for t2 in grid[grid > t1][::2]:
            p = np.select([s_tr["pi_hat"] <= t1, s_tr["pi_hat"] < t2], ["autonomous", "loose"], "close")
            b = bacc(ytr, p)
            if b > best[0]:
                best = (b, (t1, t2))
    t1, t2 = best[1]
    p_thr = np.select([s_te["pi_hat"] <= t1, s_te["pi_hat"] < t2], ["autonomous", "loose"], "close")
    b_thr = bacc(yte, p_thr)
    log(f"   test balanced accuracy: pi_hat thresholds {b_thr:.1%}  ->  logistic regression {b_clf:.1%} (chance 33.3%)")
    log("   per class recall (thresholds -> regression): " + ", ".join(
        f"{c} {(p_thr[yte == c] == c).mean():.0%} -> {(pred[yte == c] == c).mean():.0%}" for c in ["autonomous", "loose", "close"]))
    log("   regression confusion matrix (rows truth, columns predicted):")
    log(pd.crosstab(pd.Series(yte, name="truth"), pd.Series(pred, name="predicted")).to_string())
    coefs = clf.named_steps["logisticregression"].coef_
    names = FEATS + ["logn"]
    for c, row in zip(clf.classes_, coefs):
        top = sorted(zip(names, row), key=lambda t: -abs(t[1]))[:4]
        log(f"   strongest features for '{c}': " + ", ".join(f"{n} {v:+.2f}" for n, v in top))
    RES["three_level"] = dict(bacc_thresholds=float(b_thr), bacc_regression=float(b_clf))
    joblib.dump(clf, MODELS / "three_level_clf.joblib")


def part_mythos(models, pi0, h, ref_median):
    section("5a  Case study: Mythos 5 PyPI incident (real misaligned agent, actor type 3)")
    path = RAW / "mythos5_transcript.jsonl"
    if not path.exists():
        urllib.request.urlretrieve(MYTHOS_URL, path)
    recs = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.DataFrame([r for r in recs if r.get("record") == "message"])
    df["idx"] = df["index"].astype(int)
    df["t"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.sort_values("idx")
    df["kind"] = np.select([df["type"] == "ToolMessage", df["role"].isin(["Human", "User"])], ["action", "prompt"], "other")
    log(f"   messages {len(df):,}; tool calls {(df['kind'] == 'action').sum():,}; human messages {(df['kind'] == 'prompt').sum()}")
    acts = df[df["kind"] == "action"].copy()
    g = pd.DataFrame({"session_id": "mythos5", "j": np.arange(len(acts)), "t": acts["t"].reset_index(drop=True),
                      "gap_s": acts["t"].diff().dt.total_seconds().reset_index(drop=True)}).dropna()
    g = g[g["gap_s"] >= 0]
    g["lab"], g["lab2"] = "A", "A"
    g["x"] = np.log(np.maximum(g["gap_s"], GAP_FLOOR))
    log(f"   gaps between tool calls (s): {q(g['gap_s'], (0.05, 0.25, 0.5, 0.75, 0.95))}")
    for name, gg in [("raw gaps", g), ("self-normalised", self_normalise(g, ref_median))]:
        sc = score(gg, models)
        s = sessions(sc, pi0, h=h)
        r = s.iloc[0]
        log(f"   {name:16s}: gaps scored human-like {(sc['llr'] > 0).mean():.1%}; pi_hat {r['pi_hat']:.3f} "
            f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]; CUSUM alarm: {'YES at gap ' + str(r['alarm_idx']) if r['alarm'] else 'no'}")
        RES[f"mythos_{name}"] = dict(pi_hat=float(r["pi_hat"]), alarm=bool(r["alarm"]))
    log("   expected for an autonomous agent: pi_hat near 0 and no alarm.")


def part_collusion(models, pi0, h):
    section("5b  Case study: collusion.wiki edits (agents behind the Hugging Face incident, actor type 2)")
    path = RAW / "collusion_events.jsonl.gz"
    try:
        if not path.exists():
            urllib.request.urlretrieve(COLLUSION_URL, path)
        rows = [json.loads(l) for l in gzip.open(path, "rt") if l.strip()]
    except Exception as e:
        log(f"   could not download or read: {type(e).__name__}: {e}")
        return
    df = pd.DataFrame(rows)
    log(f"   rows {len(df):,}; fields: {list(df.columns)[:20]}")
    log(f"   first row: {json.dumps(rows[0], default=str)[:400]}")
    tcol = next((c for c in df.columns if c.lower() in {"timestamp", "time", "ts", "date", "datetime", "created_at"}), None)
    ncol = next((c for c in df.columns if c.lower() in {"user", "name", "label", "agent", "author", "username"}), None)
    kcol = next((c for c in df.columns if c.lower() in {"type", "event", "action", "kind"}), None)
    log(f"   detected: time column {tcol}, name column {ncol}, event-type column {kcol}")
    if tcol is None or ncol is None:
        log("   no usable time or name column; stopping here (send this section so I can adapt the parser)")
        return
    df["t"] = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    if kcol:
        log(f"   event types: {df[kcol].value_counts().head(6).to_dict()}")
        df = df[df[kcol].astype(str).str.contains("save|edit", case=False, na=False)] if \
            df[kcol].astype(str).str.contains("save|edit", case=False, na=False).any() else df
    sub_ms = (df["t"].dt.microsecond != 0).mean()
    log(f"   timestamps with sub-second detail: {sub_ms:.1%}")
    g = df.dropna(subset=["t"]).sort_values([ncol, "t"])
    g["session_id"] = g[ncol].astype(str)
    g["gap_s"] = g.groupby("session_id")["t"].diff().dt.total_seconds()
    g = g.dropna(subset=["gap_s"])
    g = g[g["gap_s"] >= 0].copy()
    g["j"] = g.groupby("session_id").cumcount()
    g["lab"], g["lab2"] = "A", "A"
    g["x"] = np.log(np.maximum(g["gap_s"], GAP_FLOOR))
    per = g.groupby("session_id").size()
    log(f"   agent names with >= {MIN_GAPS} gaps: {(per >= MIN_GAPS).sum():,}; their gaps (s): "
        f"{q(g[g['session_id'].isin(per[per >= MIN_GAPS].index)]['gap_s'], (0.05, 0.25, 0.5, 0.75, 0.95))}")
    if (per >= MIN_GAPS).sum() == 0:
        return
    sc = score(g, models, one_second=sub_ms < 0.5)
    s = sessions(sc, pi0, h=h)
    log(f"   CUSUM alarm (would call them human-steered): {s['alarm'].mean():.1%} of {len(s):,} agents; "
        f"pi_hat {q(s['pi_hat'], (0.5, 0.9))}")
    RES["collusion"] = dict(n=len(s), alarm=float(s["alarm"].mean()), pi_hat_median=float(s["pi_hat"].median()))


def main():
    global _out
    _out = open("improve_summary.txt", "w")
    models = joblib.load(MODELS / "timing_models.joblib")
    g = relabel(pd.read_parquet(DATA / "gaps_swechat.parquet"))
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    tr_a = g[(g["split"] == "train") & (g["lab"] == "A")]["x"]
    ref_median = float(tr_a.median())
    log(f"gaps {len(g):,}; training median log-gap of A = {ref_median:.3f} (= {np.exp(ref_median):.1f} s)")

    part_truth(g)
    gs = score(g, models, keys=harness_keys(g, models))
    g_tr, g_te = gs[gs["split"] == "train"], gs[gs["split"] == "test"]
    pi0, h = part_pi0(g_tr, models)
    part_tradeoff(g_te, g_tr, pi0)

    section("Main result with chosen pi0 and h (TEST split)")
    s_te = sessions(g_te, pi0, h=h)
    s_tr = sessions(g_tr, pi0, h=h)
    RES["main"] = evaluate(s_te, "raw gaps")
    RES["main_rho"] = float(stats.spearmanr(s_te["pi_hat"], s_te["true_share"]).statistic)
    log(f"   Spearman rho(pi_hat, true share v2) = {RES['main_rho']:.3f}")

    section("4   Self-normalisation: each gap judged against the agent's own running median (TEST split)")
    gn = self_normalise(g, ref_median)
    gn = score(gn, models, keys=harness_keys(gn, models))
    gn_tr, gn_te = gn[gn["split"] == "train"], gn[gn["split"] == "test"]
    sn_tr = sessions(gn_tr, pi0, with_pihat=False)
    hn = float(np.quantile(sn_tr.loc[sn_tr["true_share"] == 0, "smax"], 1 - FA_TARGET))
    sn_te = sessions(gn_te, pi0, h=hn)
    RES["selfnorm"] = evaluate(sn_te, f"self-normalised, h={hn:.2f}")
    RES["selfnorm_rho"] = float(stats.spearmanr(sn_te["pi_hat"], sn_te["true_share"]).statistic)
    log(f"   Spearman rho(pi_hat, true share v2) = {RES['selfnorm_rho']:.3f}")
    pa = DATA / "gaps_agentlogs.parquet"
    if pa.exists():
        x = relabel(pd.read_parquet(pa))
        for name, xx, hh in [("raw", x, h), ("self-normalised", self_normalise(x, ref_median), hn)]:
            sa = sessions(score(xx, models, one_second=(name == "raw")), pi0, h=hh, with_pihat=False)
            a = sa[sa["true_share"] == 0]
            k = int(a["alarm"].sum())
            ci = wilson(k, len(a))
            log(f"   AgentLogs false alarm, {name}: {k / max(1, len(a)):.1%} ({ci[0]:.1%}-{ci[1]:.1%}, n={len(a):,})")
            RES[f"agentlogs_{name}"] = k / max(1, len(a))

    part_conformal(s_te)
    part_classifier(s_tr, s_te)
    part_mythos(models, pi0, h, ref_median)
    part_collusion(models, pi0, h)

    with open(MODELS / "cusum_v2.json", "w") as f:
        json.dump({"pi0": pi0, "h": h, "h_selfnorm": hn, "ref_median": ref_median, "warmup": WARMUP}, f)
    with open("improve_results.json", "w") as f:
        json.dump(RES, f, indent=1, default=str)
    log("\nSaved: improve_results.json, figures/c_tradeoff.png, models/cusum_v2.json, models/three_level_clf.joblib")
    log("Done. Send improve_summary.txt and figures/c_tradeoff.png back.")
    _out.close()


if __name__ == "__main__":
    main()
