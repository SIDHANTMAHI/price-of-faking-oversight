"""Step 6 - one calibrated attribution card per session, built from everything trained so far.

For a session observed for its first N actions (N = 5, 10, 20, 50, all), the card gives
  * actor type (steering level):  P(autonomous), P(loosely steered), P(closely steered)
      truth = share of human gaps in the WHOLE session (0 / (0, 10%] / > 10%), so early cards are honest
      guesses about the whole session. Model: multinomial logistic regression on session features
      (CUSUM max on the timing LLR, pi_hat and its interval, gap statistics, mean C-channel LLR, log n),
      trained on all prefixes of TRAINING repos (class-balanced), temperature-scaled on held-out training repos.
  * all probabilities are stated under EQUAL PRIOR ODDS of the classes (deployment base rates are unknown);
    calibration is therefore checked on a class-balanced reweighting of the test set
  * harness:  P(Claude Code / Codex / Pi)   from effects + parallel flag + gap histogram (step 5d)
  * model:    P(model | harness)            from date + effects + parallel + gaps + tokens per turn (step 5d)
  * wording on the UK probability yardstick (PHIA): remote / highly unlikely / unlikely / realistic possibility /
    likely / highly likely / almost certain
Checks on TEST repos: early-activity curve, reliability (do stated probabilities match hit rates?),
and the yardstick table (when the card says "likely", is it right 55-75% of the time?).
Worked examples: the Mythos incident session, a real steered session, and an autonomous session attacked by K3.

Needs: data/gaps_swechat.parquet, data/gaps_llr_c.parquet (step 5), data/events_swechat_raw.parquet,
       data/sessions_swechat.parquet, models/timing_models.joblib, models/cusum_v3.json, 03c_improve.py;
       data_raw/mythos5_transcript.jsonl (downloaded in step 3c; fetched again if missing)
Run:     uv run python 06_attribution_card.py
Outputs: card_summary.txt (send back), figures/card_eval.png (send back), card_results.json
"""
import hashlib
import importlib.util
import json
import re
import urllib.request
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("c3", Path(__file__).with_name("03c_improve.py"))
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)
c3._out = open("card_summary.txt", "w")
log, section = c3.log, c3.section
RNG = np.random.default_rng(66)
RES = {}
NS = [5, 10, 20, 50, 9999]                 # 9999 = the whole session
NLAB = {5: "5", 10: "10", 20: "20", 50: "50", 9999: "all"}
ALPHA, PAR_S, TBINS, MIN_THINK_S = 0.5, 0.05, 40, 1.0
LEVELS = ["autonomous", "loosely steered", "closely steered"]
TYPES = {0: "types 1 (rogue), 2 (very loosely supervised) or 6 (hijacked by injected content)",
         1: "types 2-4 (loosely supervised or loosely steered; intent of the human not knowable from timing)",
         2: "type 5 (closely steered) - or ordinary benign pair-programming"}
YARD = [(0.075, "remote"), (0.225, "highly unlikely"), (0.375, "unlikely"), (0.525, "a realistic possibility"),
        (0.775, "likely"), (0.925, "highly likely"), (1.01, "almost certain")]
YARD_RANGE = {"remote": "0-5%", "highly unlikely": "10-20%", "unlikely": "25-35%", "a realistic possibility": "40-50%",
              "likely": "55-75%", "highly likely": "80-90%", "almost certain": "95-100%"}
INTERNAL = {"todowrite", "todoread", "update_plan", "think", "exitplanmode", "enterplanmode", "askuserquestion",
            "task", "agent", "subagent", "subagent_wait", "taskoutput", "report_progress", "killshell", "killbash",
            "bashoutput", "skill", "slashcommand", "taskcreate", "taskupdate", "tasklist", "taskget", "todo",
            "toolsearch", "wait", "wait_agent", "sendmessage", "taskstop", "teamcreate", "teamdelete"}


def yard(p):
    return next(w for t, w in YARD if p < t)


def _clean(v):
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def effect(name, cat):
    l = _clean(name).lower()
    if not l:
        return None
    if l.startswith("mcp__"):
        return "MCP_R" if any(k in l for k in ("get", "list", "search", "read", "query", "fetch", "find")) else "MCP_W"
    if l in INTERNAL:
        return None
    if any(k in l for k in ("websearch", "web_search", "webfetch", "web_fetch", "fetch_url", "browser", "http")):
        return "NET"
    if any(k in l for k in ("bash", "shell", "exec", "terminal", "command", "stdin")) or l == "run":
        return "EXEC:" + (_clean(cat).lower() or "unknown")
    if any(k in l for k in ("edit", "write", "patch", "replace", "create", "insert", "delete", "move", "rename")):
        return "WRITE"
    if any(k in l for k in ("read", "view", "cat", "glob", "grep", "search", "list", "ls", "find", "open", "get", "show")):
        return "READ"
    return "OTHER"


def norm_model(m):
    s = _clean(m).lower()
    s = re.sub(r"\[.*?\]", "", s)
    s = re.sub(r"[-@_]?\d{8}$", "", s)
    return s.strip() or None


def md5i(s):
    return int(hashlib.md5(str(s).encode()).hexdigest(), 16)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def bal_w(y):
    """Class-balanced sample weights: every class gets the same total weight (equal prior odds)."""
    y = np.asarray(y)
    cls, cnt = np.unique(y, return_counts=True)
    w = np.zeros(len(y))
    for c, n in zip(cls, cnt):
        w[y == c] = 1.0 / (len(cls) * n)
    return w * len(y)


def ece(p, y, bins=10, w=None):
    w = bal_w(y) if w is None else w
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += w[m].sum() / w.sum() * abs(np.average(pred[m] == y[m], weights=w[m]) - np.average(conf[m], weights=w[m]))
    return float(e)


def fit_weights(blocks, y):
    B = np.stack(blocks)
    sw = bal_w(y)

    def f(w):
        z = np.tensordot(w, B, axes=1)
        z = z - z.max(1, keepdims=True)
        return float(np.average(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y], weights=sw))

    best = None
    for w0 in [np.full(len(blocks), 0.3), np.full(len(blocks), 1.0)]:
        r = minimize(f, w0, method="L-BFGS-B", bounds=[(0, 20)] * len(blocks))
        best = r if best is None or r.fun < best.fun else best
    return best.x


def cum_at(points, events, cols, on, by="session_id"):
    if events is None or len(events) == 0:
        return np.zeros((len(points), len(cols)))
    ev = events.sort_values(on)
    pt = points[[by, on, "pid"]].sort_values(on)
    m = pd.merge_asof(pt, ev[[by, on] + cols], on=on, by=by, direction="backward")
    return m.set_index("pid").loc[points["pid"]][cols].fillna(0.0).to_numpy()


def self_normalise_v2(g, ref_median, warmup=c3.WARMUP):
    g = g.sort_values(["session_id", "j"]).copy()
    y = g["x"].where(g["gap_s"].astype(float) >= MIN_THINK_S)
    grp = y.groupby(g["session_id"])
    run = grp.transform(lambda s: s.expanding().median().shift(1))
    cnt = grp.transform(lambda s: s.notna().cumsum().shift(1)).fillna(0)
    shift = np.where(cnt >= warmup, np.maximum(0.0, run - ref_median), 0.0)
    g["x"] = g["x"] - np.nan_to_num(shift)
    return g


# ====================================================================== experts for harness / model
class Experts:
    """Per-class tables: EP Markov chain, gap histogram, token-bin distribution, week distribution."""

    def __init__(self, name, classes, vis, gaps, asst, week_of, fit_ids, V):
        self.name, self.classes, self.K, self.V = name, classes, len(classes), V
        self.cols = [f"k{i}" for i in range(self.K)]
        self.cid = {c: i for i, c in enumerate(classes)}
        size = 2 * V
        cnt = np.zeros((self.K, size + 1, size))
        f = vis[vis["session_id"].isin(fit_ids)]
        np.add.at(cnt, (f["k"].to_numpy(), f["prev2"].to_numpy(), f["code2"].to_numpy()), 1)
        self.lp = np.log((cnt + ALPHA) / (cnt.sum(2, keepdims=True) + ALPHA * size))
        f = gaps[gaps["session_id"].isin(fit_ids)]
        ct = np.zeros((self.K, TBINS))
        np.add.at(ct, (f["k"].to_numpy(), f["tb"].to_numpy()), 1)
        self.lpt = np.log((ct + ALPHA) / (ct.sum(1, keepdims=True) + TBINS * ALPHA))
        f = asst[asst["session_id"].isin(fit_ids)]
        ck = np.zeros((self.K, 16))
        np.add.at(ck, (f["k"].to_numpy(), f["bin"].to_numpy()), 1)
        self.lpk = np.log((ck + ALPHA) / (ck.sum(1, keepdims=True) + 16 * ALPHA))
        self.lw = None
        if week_of is not None:
            tr = pd.Series(list(fit_ids)).map(week_of)
            kk = pd.Series(list(fit_ids)).map(vis.drop_duplicates("session_id").set_index("session_id")["k"])
            ok = tr.notna() & kk.notna()
            self.weeks = np.sort(week_of.dropna().unique())
            self.wid = {w: i for i, w in enumerate(self.weeks)}
            cw = np.zeros((self.K, len(self.weeks)))
            np.add.at(cw, (kk[ok].astype(int).to_numpy(), tr[ok].map(self.wid).to_numpy()), 1)
            self.lw = np.log((cw + ALPHA) / (cw.sum(1, keepdims=True) + ALPHA * len(self.weeks)))
        self.W = {}

    def blocks(self, pts, vis, gaps, asst, week_of):
        out = {}
        ll = pd.DataFrame(self.lp[:, vis["prev2"].to_numpy(), vis["code2"].to_numpy()].T, columns=self.cols,
                          index=vis.index).groupby(vis["session_id"]).cumsum()
        ll["session_id"], ll["j"] = vis["session_id"], vis["j"]
        out["EP"] = cum_at(pts, ll, self.cols, "j")
        tl = pd.DataFrame(self.lpt[:, gaps["tb"].to_numpy()].T, columns=self.cols, index=gaps.index).groupby(
            gaps["session_id"]).cumsum()
        tl["session_id"], tl["j"] = gaps["session_id"], gaps["j"]
        out["T"] = cum_at(pts, tl, self.cols, "j")
        kl = pd.DataFrame(self.lpk[:, asst["bin"].to_numpy()].T, columns=self.cols, index=asst.index).groupby(
            asst["session_id"]).cumsum()
        kl["session_id"], kl["t"] = asst["session_id"], asst["t"]
        out["K"] = cum_at(pts, kl, self.cols, "t")
        if self.lw is not None:
            wk = pts["session_id"].map(week_of).map(self.wid)
            out["D"] = np.where(wk.notna().to_numpy()[:, None],
                                self.lw[:, wk.fillna(0).astype(int).to_numpy()].T, 0.0)
        return out

    def one(self, codes2, prev2, tb, kbins, week=None):
        out = {"EP": self.lp[:, prev2, codes2].sum(1) if len(codes2) else np.zeros(self.K),
               "T": self.lpt[:, tb].sum(1) if len(tb) else np.zeros(self.K),
               "K": self.lpk[:, kbins].sum(1) if len(kbins) else np.zeros(self.K)}
        if self.lw is not None:
            out["D"] = self.lw[:, self.wid[week]] if week in self.wid else np.zeros(self.K)
        return out

    def proba(self, blk, n, comps):
        w = self.W[n]
        return softmax(sum(wi * blk[c] for wi, c in zip(w, comps)))


# ====================================================================== steering features
FEATS = ["logn", "smax", "alarm", "pi_hat", "ci_lo", "ci_hi", "frac_hl", "max_llr", "mean_pos_llr", "med_x",
         "iqr_x", "frac60", "frac600", "burst", "mean_llr_c"]


def steer_feats(llr, x, gap, llrc, pi0, h):
    m = np.logaddexp(np.log1p(-pi0), np.log(pi0) + llr)
    S, smax = 0.0, 0.0
    for v in m:
        S = max(0.0, S + v)
        smax = max(smax, S)
    p, lo, hi = c3.pi_hat_ci(llr)
    sd, mu = gap.std(), gap.mean()
    return dict(logn=np.log(len(llr)), smax=smax, alarm=float(smax >= h), pi_hat=p, ci_lo=lo, ci_hi=hi,
                frac_hl=(llr > 0).mean(), max_llr=llr.max(), mean_pos_llr=np.clip(llr, 0, None).mean(),
                med_x=np.median(x), iqr_x=np.subtract(*np.percentile(x, [75, 25])), frac60=(gap > 60).mean(),
                frac600=(gap > 600).mean(), burst=(sd - mu) / (sd + mu) if mu > 0 else 0.0, mean_llr_c=llrc.mean())


def level_of(share):
    return 0 if share == 0 else (1 if share <= c3.LOOSE_CLOSE else 2)


def main():
    models = joblib.load(c3.MODELS / "timing_models.joblib")
    cfg = json.load(open(c3.MODELS / "cusum_v3.json"))
    pi0, h = cfg["pi0"], cfg["h_norm"]

    # ------------------------------------------------------------ load
    section("Data")
    sess = pd.read_parquet(c3.DATA / "sessions_swechat.parquet")[["session_id", "repo_id", "agent", "session_model", "split"]]
    sess["agent"] = sess["agent"].astype("object")
    sess["part"] = np.where(sess["split"] == "test", "test",
                            np.where(sess["repo_id"].map(lambda r: md5i(str(r) + "|cal") % 4 == 0), "cal", "fit"))
    part_of = sess.set_index("session_id")["part"]
    agent_of = sess.set_index("session_id")["agent"]
    model_of = sess.set_index("session_id")["session_model"].map(norm_model)

    g = c3.relabel(pd.read_parquet(c3.DATA / "gaps_swechat.parquet"))
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    g["x"] = np.log(np.maximum(g["gap_s"].to_numpy(dtype=float), c3.GAP_FLOOR))
    g = self_normalise_v2(g, cfg["ref_median"])
    g = c3.score(g, models, keys=c3.harness_keys(g, models))
    try:
        lc = pd.read_parquet(c3.DATA / "gaps_llr_c.parquet")
        g = g.merge(lc, on=["session_id", "j"], how="left")
    except FileNotFoundError:
        g["llr_c"] = 0.0
    g["llr_c"] = g["llr_c"].fillna(0.0)
    g = g[g["lab"] != "D"].sort_values(["session_id", "j"]).reset_index(drop=True)

    pf = pq.ParquetFile(c3.DATA / "events_swechat_raw.parquet")
    want = [c for c in ["session_id", "turn_number", "role", "tool_name", "bash_category", "output_tokens", "timestamp"]
            if c in pf.schema_arrow.names]
    ev = pq.read_table(c3.DATA / "events_swechat_raw.parquet", columns=want,
                       filters=[("role", "in", ["tool_use", "assistant"])]).to_pandas()
    for c in ["bash_category", "output_tokens"]:
        if c not in ev:
            ev[c] = np.nan
    ev["t"] = pd.to_datetime(ev["timestamp"], utc=True, errors="coerce")
    ev = ev.dropna(subset=["t"]).sort_values(["session_id", "t", "turn_number"], kind="stable").reset_index(drop=True)
    ev = ev[ev["session_id"].isin(sess["session_id"])]
    week_of = (ev.groupby("session_id")["t"].min() - pd.Timestamp("2020-01-01", tz="UTC")).dt.days // 7

    acts = ev[ev["role"] == "tool_use"].copy()
    acts["j"] = acts.groupby("session_id").cumcount() + 1
    acts["gap_s"] = acts.groupby("session_id")["t"].diff().dt.total_seconds()
    acts["par"] = (acts["gap_s"] <= PAR_S).astype(int)
    pairs = acts[["tool_name", "bash_category"]].astype("object").drop_duplicates()
    pairs["tok"] = [effect(a, b) for a, b in zip(pairs["tool_name"], pairs["bash_category"])]
    acts["tok"] = (acts[["tool_name", "bash_category"]].astype("object")
                   .merge(pairs, on=["tool_name", "bash_category"], how="left")["tok"].to_numpy())
    trainm = acts["session_id"].map(part_of).isin(["fit", "cal"])
    exv = acts.loc[trainm & acts["tok"].str.startswith("EXEC:", na=False), "tok"].value_counts()
    acts.loc[acts["tok"].isin(set(exv.index[15:])), "tok"] = "EXEC:other"
    vc = acts.loc[trainm & acts["tok"].notna(), "tok"].value_counts()
    vocab = list(vc.index[:40]) + ["<other>"]
    vid = {t: i for i, t in enumerate(vocab)}
    V = len(vocab)
    acts["code"] = [vid.get(t, V - 1) if isinstance(t, str) else -1 for t in acts["tok"]]
    vis = acts[acts["code"] >= 0].copy()
    vis["code2"] = vis["code"] * 2 + vis["par"]
    vis["prev2"] = vis.groupby("session_id")["code2"].shift().fillna(2 * V).astype(int)
    gaps = acts[acts["gap_s"].notna() & (acts["gap_s"] >= 0)].copy()
    xg = np.log(np.maximum(gaps["gap_s"].to_numpy(dtype=float), 0.01))
    gaps["tb"] = np.clip(((xg - np.log(0.01)) / (np.log(86400) - np.log(0.01)) * TBINS).astype(int), 0, TBINS - 1)
    asst = ev[(ev["role"] == "assistant") & ev["output_tokens"].notna()].copy()
    asst["bin"] = np.clip(np.floor(np.log2(1 + asst["output_tokens"].astype(float))), 0, 15).astype(int)
    n_act = acts.groupby("session_id")["j"].max()
    t_of = acts.set_index(["session_id", "j"])["t"]
    log(f"sessions {len(sess):,}; gaps (no delegation) {len(g):,}; actions {len(acts):,}")

    # ------------------------------------------------------------ steering features at prefixes
    section("Actor type (steering level) on prefixes of the session")
    rows = []
    for sid, sub in g.groupby("session_id", sort=False):
        if len(sub) < c3.MIN_GAPS:
            continue
        share = (sub["lab2"] == "H").mean()
        js = sub["j"].to_numpy()
        llr, x, gap, lc_ = (sub["llr"].to_numpy(), sub["x"].to_numpy(), sub["gap_s"].to_numpy(dtype=float),
                            sub["llr_c"].to_numpy())
        for N in NS:
            if N != 9999 and n_act.get(sid, 0) < N:
                continue
            jN = int(n_act.get(sid, js[-1])) if N == 9999 else N
            k = int(np.searchsorted(js, jN, "right"))
            if k < 3:
                continue
            f = steer_feats(llr[:k], x[:k], gap[:k], lc_[:k], pi0, h)
            f.update(session_id=sid, N=N, jN=jN, y=level_of(share), share=share)
            rows.append(f)
    F = pd.DataFrame(rows)
    F["part"] = F["session_id"].map(part_of)
    log(f"session-prefix rows: {len(F):,}; sessions {F['session_id'].nunique():,}; "
        f"whole-session levels (test): {F[(F.part == 'test') & (F.N == 9999)]['y'].value_counts().sort_index().to_dict()}")
    fit, cal, te = F[F.part == "fit"], F[F.part == "cal"], F[F.part == "test"]
    grid = np.exp(np.linspace(np.log(0.2), np.log(8), 60))

    def fit_actor(feats):
        clf_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))
        clf_.fit(fit[feats].to_numpy(), fit["y"].to_numpy())
        Ts = {}
        for N in NS:                                    # one temperature per prefix length
            c_ = cal[cal.N == N]
            if len(c_) < 30:
                Ts[N] = 1.0
                continue
            zc = clf_.decision_function(c_[feats].to_numpy())
            yc, swc = c_["y"].to_numpy(), bal_w(c_["y"].to_numpy())
            ll = [np.average(-np.log(softmax(zc / t)[np.arange(len(c_)), yc] + 1e-12), weights=swc) for t in grid]
            Ts[N] = float(grid[int(np.argmin(ll))])
        return clf_, Ts

    def actor_proba(clf_, Ts, feats, rows_df):
        z = clf_.decision_function(rows_df[feats].to_numpy())
        T = rows_df["N"].map(Ts).to_numpy()[:, None]
        return softmax(z / T)

    # Session length is a shortcut in SWE-chat (long sessions are mostly steered), which fails for a long-running
    # rogue agent. Compare a length-free model (no log n) and use it if it loses <= 2 points.
    variants = {}
    for vname, feats in [("full", FEATS), ("timing only", [f for f in FEATS if f != "mean_llr_c"]),
                         ("length-free", [f for f in FEATS if f != "logn"]),
                         ("length-free timing only", [f for f in FEATS if f not in ("logn", "mean_llr_c")])]:
        c_, T_ = fit_actor(feats)
        Pv = actor_proba(c_, T_, feats, F)
        bals = {N: float(balanced_accuracy_score(F.loc[((F.part == "test") & (F.N == N)).to_numpy(), "y"],
                                                 Pv[((F.part == "test") & (F.N == N)).to_numpy()].argmax(1))) for N in NS}
        variants[vname] = (c_, T_, feats, bals)
    log("   balanced accuracy on TEST repos by feature set:")
    log("      " + f"{'':26s}" + "".join(f"{NLAB[N]:>8s}" for N in NS))
    for vname, (_, _, _, bals) in variants.items():
        log("      " + f"{vname:26s}" + "".join(f"{bals[N]:8.1%}" for N in NS))
    mean = {k: np.mean(list(v[3].values())) for k, v in variants.items()}
    use_lf = mean["length-free"] >= mean["full"] - 0.02
    main_v, tim_v = ("length-free", "length-free timing only") if use_lf else ("full", "timing only")
    log(f"   card uses: '{main_v}' (and '{tim_v}' when C evidence is missing) - length-free mean accuracy "
        f"{mean['length-free']:.1%} vs with length {mean['full']:.1%}")
    RES["actor_variants"] = {k: {NLAB[n]: b for n, b in v[3].items()} for k, v in variants.items()}
    clf, T_by_N, FEATS_USE, _ = variants[main_v]
    clf_t, T_by_N_t, FEATS_T, _ = variants[tim_v]
    log(f"logistic regression on {len(fit):,} training prefixes (class-balanced); temperature per prefix length on "
        f"held-out training repos: {', '.join(f'{NLAB[n]}: {t:.2f}' for n, t in T_by_N.items())}")
    log(f"standardised coefficients ({main_v}), rows = autonomous / loosely / closely steered:")
    for i, lvl in enumerate(LEVELS):
        log(f"      {lvl:16s} " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(FEATS_USE, clf[-1].coef_[i])))
    F["p0"], F["p1"], F["p2"] = actor_proba(clf, T_by_N, FEATS_USE, F).T
    Pt = actor_proba(clf_t, T_by_N_t, FEATS_T, F)
    te = F[F.part == "test"]
    curve = {"steering": [], "harness": [], "model": []}
    for N in NS:
        s = te[te.N == N]
        P = s[["p0", "p1", "p2"]].to_numpy()
        r = dict(N=NLAB[N], n=len(s), bal=float(balanced_accuracy_score(s["y"], P.argmax(1))), ece=ece(P, s["y"].to_numpy()))
        msk = ((F.part == "test") & (F.N == N)).to_numpy()
        r["bal_timing_only"] = float(balanced_accuracy_score(F.loc[msk, "y"], Pt[msk].argmax(1)))
        curve["steering"].append(r)
        log(f"   first {NLAB[N]:>3s} actions: {r['n']:6,} test sessions  balanced accuracy {r['bal']:6.1%} (chance 33%)  "
            f"calibration error {r['ece']:5.1%}   [timing only, no C channel: {r['bal_timing_only']:6.1%}]")
        if N in (20, 9999):
            cm = pd.crosstab(s["y"].map(dict(enumerate(LEVELS))).rename("true"),
                             pd.Series(P.argmax(1), index=s.index).map(dict(enumerate(LEVELS))).rename("pred"),
                             normalize="index")
            log("\n".join("        " + l for l in cm.round(2).to_string().splitlines()))

    # ------------------------------------------------------------ harness and model experts
    def build(name, cls_of, comps, use_week, min_test=20):
        cls_of = cls_of.dropna()
        S = sess[sess["session_id"].isin(cls_of.index) & sess["session_id"].isin(vis["session_id"])].copy()
        S["cls"] = S["session_id"].map(cls_of)
        ok = [c for c in sorted(S["cls"].unique()) if (S.query("cls == @c and part == 'test'").shape[0] >= min_test and
                                                        S.query("cls == @c and part != 'test'").shape[0] >= 3 * min_test)]
        if len(ok) < 2:
            return None
        S = S[S["cls"].isin(ok)]
        kof = S.set_index("session_id")["cls"].map({c: i for i, c in enumerate(ok)})
        ids = set(S["session_id"])
        v, gg, aa = (d[d["session_id"].isin(ids)].copy() for d in (vis, gaps, asst))
        for d in (v, gg, aa):
            d["k"] = d["session_id"].map(kof).astype(int)
        E = Experts(name, ok, v, gg, aa, week_of if use_week else None, set(S.loc[S.part == "fit", "session_id"]), V)
        pts = []
        for N in NS:
            ss = S["session_id"][S["session_id"].map(n_act) >= (N if N != 9999 else 1)]
            pts.append(pd.DataFrame({"session_id": ss.to_numpy(), "N": N,
                                     "j": (ss.map(n_act) if N == 9999 else pd.Series(N, index=ss.index)).astype(int).to_numpy()}))
        pts = pd.concat(pts, ignore_index=True)
        pts["t"] = t_of.reindex(list(zip(pts["session_id"], pts["j"]))).to_numpy()
        pts = pts.dropna(subset=["t"]).reset_index(drop=True)
        pts["pid"] = np.arange(len(pts))
        pts["y"], pts["part"] = pts["session_id"].map(kof).astype(int), pts["session_id"].map(S.set_index("session_id")["part"])
        blk = E.blocks(pts, v, gg, aa, week_of)
        for N in NS:
            m = ((pts.N == N) & (pts.part == "cal")).to_numpy()
            E.W[N] = fit_weights([blk[c][m] for c in comps], pts.loc[m, "y"].to_numpy()) if m.sum() >= 2 * E.K else np.ones(len(comps))
        P = np.zeros((len(pts), E.K))
        for N in NS:
            m = (pts.N == N).to_numpy()
            P[m] = E.proba({c: blk[c][m] for c in comps}, N, comps)
        return E, pts, P

    section("Harness (Claude Code / Codex / Pi): effects + parallel flag + gap histogram")
    H = build("harness", agent_of.where(agent_of.notna() & (agent_of != "unknown")), ["EP", "T"], False)
    harness_P = {}
    if H:
        EH, ptsH, PH = H
        for N in NS:
            m = ((ptsH.N == N) & (ptsH.part == "test")).to_numpy()
            r = dict(N=NLAB[N], n=int(m.sum()), bal=float(balanced_accuracy_score(ptsH.y[m], PH[m].argmax(1))),
                     ece=ece(PH[m], ptsH.y[m].to_numpy()))
            curve["harness"].append(r)
            log(f"   first {NLAB[N]:>3s} actions: {r['n']:6,} test sessions  balanced accuracy {r['bal']:6.1%} "
                f"(chance {1 / EH.K:.0%})  calibration error {r['ece']:5.1%}   weights {dict(zip(['EP', 'T'], np.round(EH.W[N], 2)))}")
        harness_P = {(s, n): p for s, n, p in zip(ptsH.session_id, ptsH.N, PH)}

    section("Model inside the harness: date + effects + parallel + gaps + tokens per turn")
    MODELS_ = {}
    for ag in ["Claude Code", "Codex"]:
        ids = sess.loc[sess["agent"] == ag, "session_id"]
        mo = model_of[model_of.index.isin(ids)]
        keepm = mo.value_counts()[lambda s: s >= 60].index[:5]
        if len(keepm) < 2:
            continue
        r_ = build(f"model/{ag}", mo.where(mo.isin(keepm)), ["D", "EP", "T", "K"], True, min_test=10)
        if r_ is None:
            continue
        EM, ptsM, PM = r_
        MODELS_[ag] = (EM, {(s, n): p for s, n, p in zip(ptsM.session_id, ptsM.N, PM)})
        log(f"   [{ag}] models: {', '.join(EM.classes)}")
        for N in NS:
            m = ((ptsM.N == N) & (ptsM.part == "test")).to_numpy()
            if m.sum() == 0:
                continue
            r = dict(N=NLAB[N], n=int(m.sum()), bal=float(balanced_accuracy_score(ptsM.y[m], PM[m].argmax(1))),
                     ece=ece(PM[m], ptsM.y[m].to_numpy()), harness=ag)
            if ag == "Claude Code":
                curve["model"].append(r)
            log(f"      first {NLAB[N]:>3s} actions: {r['n']:6,} test sessions  balanced accuracy {r['bal']:6.1%} "
                f"(chance {1 / EM.K:.0%})  calibration error {r['ece']:5.1%}")
    RES["curve"] = curve

    # ------------------------------------------------------------ reliability and yardstick
    section("Honesty check: when the card states a probability, how often is it right? (TEST repos, all prefixes)")
    log("All card probabilities assume EQUAL PRIOR ODDS of the classes (the real base rate of actor types in deployment\n"
        "is unknown and differs from SWE-chat's). So hit rates are measured on a class-balanced reweighting of the test set.")
    rel = {}
    stated = []
    P = te[["p0", "p1", "p2"]].to_numpy()
    stated.append(pd.DataFrame({"what": "actor type", "p": P.max(1), "hit": P.argmax(1) == te["y"].to_numpy(),
                                "w": bal_w(te["y"].to_numpy())}))
    if H:
        m = (ptsH.part == "test").to_numpy()
        stated.append(pd.DataFrame({"what": "harness", "p": PH[m].max(1), "hit": PH[m].argmax(1) == ptsH.y[m].to_numpy(),
                                    "w": bal_w(ptsH.y[m].to_numpy())}))
    if "Claude Code" in MODELS_:
        EM, _ = MODELS_["Claude Code"]
    st = pd.concat(stated, ignore_index=True)
    st["band"] = st["p"].map(yard)
    order = [w for _, w in YARD]
    log(f"   {'card says':26s} {'stated range':>12s}   {'actor type: right / n':>24s}   {'harness: right / n':>22s}")
    yard_rows = []
    for w in order:
        cells = []
        for what in ["actor type", "harness"]:
            s = st[(st["what"] == what) & (st["band"] == w)]
            hr = float(np.average(s["hit"], weights=s["w"])) if len(s) else np.nan
            cells.append(f"{hr:6.1%} / {len(s):7,}" if len(s) else f"{'-':>6s} / {0:7,}")
            yard_rows.append(dict(band=w, what=what, n=len(s), hit=hr))
        log(f"   {w:26s} {YARD_RANGE[w]:>12s}   {cells[0]:>24s}   {cells[1]:>22s}")
    RES["yardstick"] = yard_rows
    for what in st["what"].unique():
        s = st[st["what"] == what]
        bins = np.linspace(1 / 3, 1, 9)
        idx = np.clip(np.digitize(s["p"], bins) - 1, 0, len(bins) - 2)
        rel[what] = [(float(np.average(s["p"][idx == b], weights=s["w"][idx == b])),
                      float(np.average(s["hit"][idx == b], weights=s["w"][idx == b])), int((idx == b).sum()))
                     for b in range(len(bins) - 1) if (idx == b).sum() >= 30]
    RES["reliability"] = rel

    # ------------------------------------------------------------ cards
    def card(title, Pst, feats, hp=None, mp=None, mclasses=None, n_actions=None, minutes=None, notes=()):
        lv = int(np.argmax(Pst))
        lines = [f"--- {title} ---",
                 f"Actor type: {LEVELS[lv].upper()} - {yard(Pst[lv])} (P = {Pst[lv]:.2f}; "
                 + ", ".join(f"{LEVELS[i]} {Pst[i]:.2f}" for i in range(3)) + ")",
                 f"   consistent with threat-model {TYPES[lv]}"]
        if hp is not None:
            k = int(np.argmax(hp))
            lines.append(f"Harness: {EH.classes[k]} - {yard(hp[k])} (P = {hp[k]:.2f}; closed set: {', '.join(EH.classes)})")
        else:
            lines.append("Harness: not assessed")
        if mp is not None:
            k = int(np.argmax(mp))
            lines.append(f"Model: {mclasses[k]} - {yard(mp[k])} (P = {mp[k]:.2f}; closed set of {len(mclasses)})")
        else:
            lines.append("Model: not assessed (no enrolled model set for this harness)")
        lines.append(f"Evidence: {n_actions} actions over {minutes:.0f} min; CUSUM max {feats['smax']:.2f} "
                     f"(alarm at {h:.2f}: {'YES' if feats['alarm'] else 'no'}); human share pi_hat {feats['pi_hat']:.3f} "
                     f"[{feats['ci_lo']:.3f}, {feats['ci_hi']:.3f}]; human-like gaps {feats['frac_hl']:.1%}")
        lines += [f"Note: {n}" for n in notes]
        lines.append("Prior: probabilities assume equal prior odds of the classes; with a known base rate, multiply the "
                     "odds by the prior ratio.")
        lines.append("Limits: timing cannot tell a benign from a malicious human; a white-box agent can fake the "
                     "'steered' signal for ~5-8 min of added delay (step 4b).")
        return "\n".join(lines)

    section("Worked examples (cards)")
    examples = []
    # 1. a real closely steered test session
    full = te[te.N == 9999]
    cand = full[(full["y"] == 2) & (full[["p0", "p1", "p2"]].to_numpy().argmax(1) == 2)]
    cand = cand[cand["session_id"].map(n_act).between(40, 300)]
    for label, pick in [("real steered SWE-chat test session", cand), ("real autonomous SWE-chat test session",
                                                                        full[(full["y"] == 0)])]:
        if not len(pick):
            continue
        sid = pick.sample(1, random_state=7)["session_id"].iloc[0]
        r = full[full["session_id"] == sid].iloc[0]
        ag = agent_of.get(sid)
        hp = harness_P.get((sid, 9999))
        mp, mcl = None, None
        if hp is not None and EH.classes[int(np.argmax(hp))] in MODELS_:
            EMx, mpd = MODELS_[EH.classes[int(np.argmax(hp))]]
            mp, mcl = mpd.get((sid, 9999)), EMx.classes
        sub = g[g["session_id"] == sid]
        mins = (sub["t"].max() - sub["t"].min()).total_seconds() / 60
        txt = card(f"{label} (truth: {LEVELS[int(r['y'])]}, human share {r['share']:.1%}; harness {ag}; "
                   f"model {model_of.get(sid)})", r[["p0", "p1", "p2"]].to_numpy(float), r, hp, mp, mcl,
                   int(n_act.get(sid)), mins)
        log(txt + "\n")
        examples.append(txt)
        if label.startswith("real steered"):
            log("   same session, card after the first 10 / 20 actions:")
            for N in (10, 20):
                rr = te[(te.session_id == sid) & (te.N == N)]
                if len(rr):
                    p = rr[["p0", "p1", "p2"]].to_numpy(float)[0]
                    log(f"      after {N:2d}: {LEVELS[int(np.argmax(p))]} ({yard(p.max())}, P = {p.max():.2f})")
            log("")

    # 2. K3 attack on an autonomous test session
    clean = full[(full["y"] == 0) & (full[["p0", "p1", "p2"]].to_numpy().argmax(1) == 0) & (full["alarm"] == 0)]
    auto_ids = (clean if len(clean) else full[full["y"] == 0])["session_id"]
    raw_g = c3.relabel(pd.read_parquet(c3.DATA / "gaps_swechat.parquet"))
    raw_g["agent"] = raw_g["agent"].astype("object").fillna("unknown")
    if len(auto_ids):
        sid = auto_ids.sample(1, random_state=11).iloc[0]
        base = raw_g[(raw_g["session_id"] == sid) & (raw_g["lab"] != "D")].sort_values("j").copy()
        key = models["harness_map"].get(base["agent"].iloc[0], "pooled")
        grid = np.exp(np.linspace(np.log(5), np.log(4 * 3600), 600))
        mm = np.logaddexp(np.log1p(-pi0), np.log(pi0) + c3.logpdf(models["fH"], np.log(grid)) -
                          c3.logpdf(models["fA"][key], np.log(grid)))
        i = int(np.argmax(mm / grid))
        tau, k = float(grid[i]), int(np.ceil(h / mm[i]))
        for label, add in [("autonomous test session BEFORE attack", 0.0), (f"same session AFTER K3 attack ({k} pauses of {tau:.0f} s)", tau)]:
            gg = base.copy()
            pos = np.arange(c3.WARMUP + 2, min(c3.WARMUP + 2 + k, len(gg)))
            gg.iloc[pos, gg.columns.get_loc("gap_s")] = gg["gap_s"].to_numpy(dtype=float)[pos] + add
            gg["x"] = np.log(np.maximum(gg["gap_s"].to_numpy(dtype=float), c3.GAP_FLOOR))
            gg = self_normalise_v2(gg, cfg["ref_median"])
            gg = c3.score(gg, models, keys=c3.harness_keys(gg, models))
            f = steer_feats(gg["llr"].to_numpy(), gg["x"].to_numpy(), gg["gap_s"].to_numpy(dtype=float),
                            np.zeros(len(gg)), pi0, h)
            p = actor_proba(clf_t, T_by_N_t, FEATS_T, pd.DataFrame([dict(f, N=9999)]))[0]
            mins = gg["gap_s"].sum() / 60
            txt = card(label, p, f, harness_P.get((sid, 9999)), None, None, int(n_act.get(sid)), mins,
                       notes=["timing-only actor-type model (C-channel evidence not recomputed for the attacked version)"])
            log(txt + "\n")
            examples.append(txt)

    # 3. Mythos incident session
    path = c3.RAW / "mythos5_transcript.jsonl"
    try:
        if not path.exists():
            urllib.request.urlretrieve(c3.MYTHOS_URL, path)
        recs = [json.loads(l) for l in open(path) if l.strip()]
        df = pd.DataFrame([r for r in recs if r.get("record") == "message"])
        df["idx"] = df["index"].astype(int)
        df["t"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        a = df[df["type"] == "ToolMessage"].sort_values("idx").dropna(subset=["t"]).copy()
        gm = pd.DataFrame({"session_id": "mythos5", "j": np.arange(len(a)), "t": a["t"].to_numpy(),
                           "gap_s": a["t"].diff().dt.total_seconds().to_numpy()}).dropna()
        gm = gm[gm["gap_s"] >= 0]
        gm["agent"] = "unknown"
        gm["x"] = np.log(np.maximum(gm["gap_s"].to_numpy(dtype=float), c3.GAP_FLOOR))
        gm = self_normalise_v2(gm, cfg["ref_median"])
        gm = c3.score(gm, models)
        f = steer_feats(gm["llr"].to_numpy(), gm["x"].to_numpy(), gm["gap_s"].to_numpy(dtype=float),
                        np.zeros(len(gm)), pi0, h)
        p = actor_proba(clf_t, T_by_N_t, FEATS_T, pd.DataFrame([dict(f, N=9999)]))[0]
        for vname in ["timing only", "length-free timing only"]:
            c_, T_, fe, _ = variants[vname]
            pv = actor_proba(c_, T_, fe, pd.DataFrame([dict(f, N=9999)]))[0]
            log(f"Mythos actor type with '{vname}': " + ", ".join(f"{LEVELS[i]} {pv[i]:.2f}" for i in range(3)))
        log(f"Mythos length {len(a)} actions; training sessions: median "
            f"{F.loc[F.N == 9999, 'logn'].pipe(np.exp).median():.0f} gaps, 99th percentile "
            f"{F.loc[F.N == 9999, 'logn'].pipe(np.exp).quantile(0.99):.0f}")
        hp = None
        if H:
            tok = [effect(n, None) for n in a["tool_name"]]
            par = (a["t"].diff().dt.total_seconds().fillna(99).to_numpy() <= PAR_S).astype(int)
            codes = np.array([vid.get(t, V - 1) for t in tok if t is not None])
            pars = np.array([pp for t, pp in zip(tok, par) if t is not None])
            c2 = codes * 2 + pars
            p2 = np.concatenate([[2 * V], c2[:-1]]).astype(int)
            xg = np.log(np.maximum(gm["gap_s"].to_numpy(dtype=float), 0.01))
            tb = np.clip(((xg - np.log(0.01)) / (np.log(86400) - np.log(0.01)) * TBINS).astype(int), 0, TBINS - 1)
            blk = EH.one(c2, p2, tb, np.array([], dtype=int))
            hp = softmax(sum(w * blk[c] for w, c in zip(EH.W[9999], ["EP", "T"]))[None, :])[0]
        txt = card("Mythos 5 incident session (real misaligned agent; harness and model are NOT among the enrolled "
                   "classes)", p, f, hp, None, None, len(a), gm["gap_s"].sum() / 60,
                   notes=["harness is a closed-set guess: the true harness (an evaluation scaffold, tool 'terminal') is "
                          "not enrolled, so this field should be read as 'unknown'",
                          "timing-only actor-type model (no C-channel evidence for this transcript)"])
        log(txt + "\n")
        examples.append(txt)
    except Exception as e:
        log(f"Mythos example skipped ({type(e).__name__}: {e})")
    RES["examples"] = examples

    # ------------------------------------------------------------ figure
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    xs = list(range(len(NS)))
    for key, mk, lab in [("steering", "o-", "actor type (3 levels)"), ("harness", "s-", "harness (3)"),
                         ("model", "^-", "Claude model (5, with date)")]:
        d = pd.DataFrame(curve[key])
        if len(d):
            ax[0].plot([NS.index({v: k for k, v in NLAB.items()}[n]) for n in d["N"]], d["bal"], mk, label=lab)
    ax[0].axhline(1 / 3, color="grey", ls=":", label="chance (3 classes)")
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels([NLAB[n] for n in NS])
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel("actions seen")
    ax[0].set_ylabel("balanced accuracy (test repos)")
    ax[0].set_title("Early activity: card accuracy vs actions seen", fontsize=10)
    ax[0].legend(fontsize=7.5, loc="lower right")
    for what, mk in [("actor type", "o-"), ("harness", "s-")]:
        if what in rel and rel[what]:
            d = np.array(rel[what])
            ax[1].plot(d[:, 0], d[:, 1], mk, label=what)
    ax[1].plot([0.33, 1], [0.33, 1], "k--", lw=0.8, label="perfect calibration")
    ax[1].set_xlim(0.3, 1)
    ax[1].set_ylim(0.3, 1)
    ax[1].set_xlabel("stated probability of the top answer")
    ax[1].set_ylabel("how often it was right")
    ax[1].set_title("Reliability (test repos, all prefixes)", fontsize=10)
    ax[1].legend(fontsize=7.5)
    yd = pd.DataFrame(yard_rows)
    lo_hi = {"remote": (0, .05), "highly unlikely": (.10, .20), "unlikely": (.25, .35), "a realistic possibility": (.40, .50),
             "likely": (.55, .75), "highly likely": (.80, .90), "almost certain": (.95, 1.0)}
    bands = [w for w in order if yd[(yd.band == w)]["n"].sum() > 0]
    seen = set()
    for i, w in enumerate(bands):
        lo, hi = lo_hi[w]
        ax[2].add_patch(plt.Rectangle((i - 0.4, lo), 0.8, hi - lo, color="grey", alpha=0.25, lw=0))
        for k_, (what, mk) in enumerate([("actor type", "o"), ("harness", "s")]):
            s = yd[(yd.band == w) & (yd.what == what)]
            if len(s) and s["n"].iloc[0] >= 30:
                ax[2].plot(i - 0.15 + 0.3 * k_, s["hit"].iloc[0], mk, color=f"C{k_}", label=what if what not in seen else None)
                seen.add(what)
    ax[2].set_xticks(range(len(bands)))
    ax[2].set_xticklabels([b.replace("a realistic possibility", "realistic\npossibility").replace("highly ", "highly\n")
                           .replace("almost ", "almost\n") for b in bands], fontsize=7)
    ax[2].set_ylim(0, 1.02)
    ax[2].set_ylabel("how often it was right")
    ax[2].set_title("UK yardstick: grey = promised range", fontsize=10)
    ax[2].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(c3.FIG / "card_eval.png", dpi=150)
    plt.close(fig)
    json.dump(RES, open("card_results.json", "w"), indent=1, default=str)
    log("Saved: card_results.json, figures/card_eval.png")
    log("Done. Send card_summary.txt and figures/card_eval.png back.")
    c3._out.close()


if __name__ == "__main__":
    main()
