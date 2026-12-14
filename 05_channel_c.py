"""Step 5 - channel C: WHAT the agent does (not WHEN).

5a  Which harness is it?  A first-order Markov chain of actions per harness, P_k(a_t | a_{t-1}).
    After n actions:  P(k | a_1..a_n) = softmax_k( sum_t log P_k(a_t | a_{t-1}) / T_n ),
    with a temperature T_n fitted on held-out TRAINING repos (honest probabilities).
    Three views of the same actions, from most to least information:
        names    raw tool names (+ shell command family)        -> upper bound
        effects  READ / WRITE / EXEC:<command family> / NET / MCP; internal steps (todo lists,
                 sub-agents, plan updates) are invisible and dropped  -> what a log of effects shows
        coarse   effects without the command family              -> what almost any observer sees
    Also: which MODEL (inside one harness), and whether an unseen harness (AgentLogs / Copilot) is
    recognised as unknown.
5b  Did a human really intervene at this gap?  After a real prompt the agent usually changes course;
    after a faked pause it just carries on. Per gap, compare the W=5 visible actions before and after it
    (distance between the two action mixes, new action types, transition H-vs-A log-ratio, ...),
    logistic regression on TRAINING gaps -> a calibrated per-gap log-likelihood ratio
        LLR_C = logit P(H | features) - logit P(H)        (same units as the timing LLR)
5c  Preview of fusion: CUSUM on LLR_timing + LLR_C (threshold re-calibrated on training repos), and the
    step-4b attacker (adaptive, white box, stops at the first alarm) replayed against it.
    Does C raise the price of faking oversight?

Needs: data/events_swechat_raw.parquet, data/gaps_swechat.parquet, data/sessions_swechat.parquet,
       data/gaps_agentlogs.parquet (optional), models/timing_models.joblib, models/cusum_v3.json, 03c_improve.py
Run:     uv run python 05_channel_c.py
Outputs: c_channel_summary.txt (send back), figures/c_channel.png (send back),
         c_channel_results.json, data/gaps_llr_c.parquet, models/channel_c.joblib
"""
import hashlib
import importlib.util
import json
import re
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

spec = importlib.util.spec_from_file_location("c3", Path(__file__).with_name("03c_improve.py"))
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)
c3._out = open("c_channel_summary.txt", "w")
log, section, q = c3.log, c3.section, c3.q
RNG = np.random.default_rng(5)
RES = {}

NS = [1, 2, 3, 5, 10, 20, 50]          # prefix lengths (actions seen so far)
ALPHA = 0.5                            # add-alpha smoothing of the Markov chains
W = 5                                  # window (visible actions) before / after a gap in 5b
MIN_THINK_S = 1.0
INTERNAL = {"todowrite", "todoread", "update_plan", "think", "exitplanmode", "enterplanmode", "askuserquestion",
            "task", "agent", "subagent", "subagent_wait", "taskoutput", "report_progress", "killshell", "killbash",
            "bashoutput", "skill", "slashcommand", "taskcreate", "taskupdate", "tasklist", "taskget", "todo",
            "toolsearch", "wait", "wait_agent", "sendmessage", "taskstop", "teamcreate", "teamdelete"}


# ------------------------------------------------------------------ tokens
def _clean(v):
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def effect(name, cat, coarse=False):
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
        return "EXEC" if coarse else "EXEC:" + (_clean(cat).lower() or "unknown")
    if any(k in l for k in ("edit", "write", "patch", "replace", "create", "insert", "delete", "move", "rename")):
        return "WRITE"
    if any(k in l for k in ("read", "view", "cat", "glob", "grep", "search", "list", "ls", "find", "open", "get", "show")):
        return "READ"
    return "OTHER"


def name_token(name, cat):
    n = _clean(name)
    if not n:
        return None
    e = effect(n, cat)
    return n + ":" + (_clean(cat).lower() or "?") if e and e.startswith("EXEC") else n


def tokens(df, view):
    """Map each (tool_name, bash_category) pair once, then broadcast."""
    pairs = df[["tool_name", "bash_category"]].astype("object").drop_duplicates()
    f = {"names": name_token, "effects": lambda a, b: effect(a, b), "coarse": lambda a, b: effect(a, b, True)}[view]
    pairs["tok"] = [f(a, b) for a, b in zip(pairs["tool_name"], pairs["bash_category"])]
    out = df[["tool_name", "bash_category"]].astype("object").merge(pairs, on=["tool_name", "bash_category"], how="left")
    return out["tok"].to_numpy()


def encode(tok, train_mask, max_v, exec_cap=None):
    s = pd.Series(tok, dtype="object")
    if exec_cap is not None:                                   # keep only the most common command families
        ex = s[train_mask & s.str.startswith("EXEC:", na=False)].value_counts()
        rare = set(ex.index[exec_cap:])
        s = s.where(~s.isin(rare), "EXEC:other")
    vc = s[train_mask & s.notna()].value_counts()
    vocab = list(vc.index[:max_v]) + ["<other>"]
    idx = {t: i for i, t in enumerate(vocab)}
    codes = np.array([-1 if t is None or (not isinstance(t, str)) else idx.get(t, len(vocab) - 1) for t in s])
    return codes, vocab


def split_of(repo_id, salt=""):
    h = int(hashlib.md5((str(repo_id) + salt).encode()).hexdigest(), 16)
    return h


def norm_model(m):
    s = _clean(m).lower()
    s = re.sub(r"\[.*?\]", "", s)
    s = re.sub(r"[-@_]?\d{8}$", "", s)
    return s.strip() or None


# ------------------------------------------------------------------ 5a machinery
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def logloss(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def fit_chain(seq, cls_idx, K, V):
    """seq: DataFrame session_id, pos, code, prev (V = start). Returns log P[k, prev, next] and log U[k, next]."""
    cnt = np.zeros((K, V + 1, V))
    np.add.at(cnt, (cls_idx, seq["prev"].to_numpy(), seq["code"].to_numpy()), 1)
    lp = np.log((cnt + ALPHA) / (cnt.sum(2, keepdims=True) + ALPHA * V))
    uni = cnt.sum(1)
    lu = np.log((uni + ALPHA) / (uni.sum(1, keepdims=True) + ALPHA * V))
    return lp, lu


def run_task(seq, cls_of, part_of, title, ns=NS, min_test=20, keep=None, week_of=None):
    """seq: session_id, pos, code (codes >= 0). cls_of: session -> class name. part_of: session -> fit/cal/test."""
    seq = seq[seq["session_id"].map(cls_of).notna()].copy()
    classes = sorted(seq.drop_duplicates("session_id")["session_id"].map(cls_of).value_counts().index)
    sess = seq.drop_duplicates("session_id")[["session_id"]].copy()
    sess["cls"], sess["part"] = sess["session_id"].map(cls_of), sess["session_id"].map(part_of)
    ok = [c for c in classes if (sess.query("cls == @c and part == 'test'").shape[0] >= min_test
                                 and sess.query("cls == @c and part != 'test'").shape[0] >= 3 * min_test)]
    if len(ok) < 2:
        log(f"   [{title}] fewer than 2 classes with enough sessions - skipped")
        return None
    classes = ok
    cid = {c: i for i, c in enumerate(classes)}
    seq = seq[seq["session_id"].map(cls_of).isin(classes)].sort_values(["session_id", "pos"]).copy()
    V = int(seq["code"].max()) + 1 if keep is None else keep
    seq["prev"] = seq.groupby("session_id")["code"].shift().fillna(V).astype(int)
    seq["k"] = seq["session_id"].map(cls_of).map(cid).to_numpy()
    seq["part"] = seq["session_id"].map(part_of)
    fit = seq[seq["part"] == "fit"]
    lp, lu = fit_chain(fit, fit["k"].to_numpy(), len(classes), V)
    ll = lp[:, seq["prev"].to_numpy(), seq["code"].to_numpy()].T
    l0 = lu[:, seq["code"].to_numpy()].T
    cols = [f"c{i}" for i in range(len(classes))]
    cum = pd.DataFrame(ll, columns=cols, index=seq.index).groupby(seq["session_id"]).cumsum()
    cum0 = pd.DataFrame(l0, columns=cols, index=seq.index).groupby(seq["session_id"]).cumsum()
    counts = sess[sess["cls"].isin(classes)].groupby(["part", "cls"]).size().unstack(0).fillna(0).astype(int)
    log(f"\n   [{title}] classes: " + ", ".join(f"{c} (fit {counts.loc[c].get('fit', 0)}, test {counts.loc[c].get('test', 0)})"
                                            for c in classes))
    lpw = None
    if week_of is not None:                       # date control: log P(week | class) from training sessions
        sw = sess[sess["cls"].isin(classes)].copy()
        sw["week"] = sw["session_id"].map(week_of)
        trw = sw[sw["part"] != "test"]
        weeks = np.sort(sw["week"].dropna().unique())
        wid = {w: i for i, w in enumerate(weeks)}
        cw = np.zeros((len(classes), len(weeks)))
        np.add.at(cw, (trw["cls"].map(cid).to_numpy(), trw["week"].map(wid).to_numpy()), 1)
        lpw_tab = np.log((cw + ALPHA) / (cw.sum(1, keepdims=True) + ALPHA * len(weeks)))
        lpw = lambda ids: lpw_tab[:, ids.map(week_of).map(wid).to_numpy()].T
        span = sw.groupby("cls")["week"].agg(["min", "max"])
        log("      active weeks per class (week index): " + ", ".join(f"{c} {int(r['min'])}-{int(r['max'])}" for c, r in span.iterrows()))
    rows = []
    for n in ns:
        at = seq["pos"] == n - 1
        cal, te = at & (seq["part"] == "cal"), at & (seq["part"] == "test")
        if te.sum() < 2 * len(classes) or cal.sum() < 2 * len(classes):
            continue
        Lc, yc = cum.loc[cal, cols].to_numpy(), seq.loc[cal, "k"].to_numpy()
        Lt, yt = cum.loc[te, cols].to_numpy(), seq.loc[te, "k"].to_numpy()
        grid = np.exp(np.linspace(np.log(0.3), np.log(300), 60))
        T = grid[int(np.argmin([logloss(softmax(Lc / t), yc) for t in grid]))]
        p_raw, p = softmax(Lt), softmax(Lt / T)
        p0 = softmax(cum0.loc[te, cols].to_numpy())
        r = dict(n=n, n_test=int(te.sum()), acc=float((p.argmax(1) == yt).mean()),
                 bal=float(balanced_accuracy_score(yt, p.argmax(1))),
                 bal_order0=float(balanced_accuracy_score(yt, p0.argmax(1))),
                 ll=logloss(p, yt), ece_raw=float(ece(p_raw, yt)), ece=float(ece(p, yt)), T=float(T))
        if lpw is not None:
            Wt = lpw(seq.loc[te, "session_id"])
            r["bal_date"] = float(balanced_accuracy_score(yt, Wt.argmax(1)))
            pd_, pa_ = Wt.argmax(1), (Wt + Lt / T).argmax(1)
            r["bal_date_actions"] = float(balanced_accuracy_score(yt, pa_))
            boot = []
            for _ in range(200):                                    # bootstrap over test sessions
                bi = RNG.integers(0, len(yt), len(yt))
                if len(np.unique(yt[bi])) == len(classes):
                    boot.append(balanced_accuracy_score(yt[bi], pa_[bi]) - balanced_accuracy_score(yt[bi], pd_[bi]))
            r["gain_ci"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else [np.nan, np.nan]
        rows.append(r)
        log(f"      n={n:3d} actions: {r['n_test']:6,} test sessions  accuracy {r['acc']:6.1%}  balanced {r['bal']:6.1%} "
            f"(chance {1 / len(classes):.0%}; order-0 {r['bal_order0']:6.1%})  calibration error {r['ece_raw']:5.1%} "
            f"-> {r['ece']:5.1%} (T={T:.1f})")
        if lpw is not None:
            log(f"               date control: session date alone {r['bal_date']:6.1%}   date + actions {r['bal_date_actions']:6.1%}"
                f"   (gain from actions beyond the date: {r['bal_date_actions'] - r['bal_date']:+.1%}, "
                f"95% CI {r['gain_ci'][0]:+.1%} to {r['gain_ci'][1]:+.1%})")
        if n == 10:
            cm = pd.crosstab(pd.Series([classes[i] for i in yt], name="true"),
                             pd.Series([classes[i] for i in p.argmax(1)], name="pred"), normalize="index")
            log("      confusion at n=10 (rows: true, share of row):\n" +
                "\n".join("         " + line for line in cm.round(2).to_string().splitlines()))
    return dict(classes=classes, rows=rows, lp=lp, lu=lu, T={r["n"]: r["T"] for r in rows})


# ------------------------------------------------------------------ timing (as the deployed detector)
def self_normalise_v2(g, ref_median, warmup=c3.WARMUP):
    g = g.sort_values(["session_id", "j"]).copy()
    y = g["x"].where(g["gap_s"].astype(float) >= MIN_THINK_S)
    grp = y.groupby(g["session_id"])
    run = grp.transform(lambda s: s.expanding().median().shift(1))
    cnt = grp.transform(lambda s: s.notna().cumsum().shift(1)).fillna(0)
    shift = np.where(cnt >= warmup, np.maximum(0.0, run - ref_median), 0.0)
    g["x"] = g["x"] - np.nan_to_num(shift)
    return g


def main():
    models = joblib.load(c3.MODELS / "timing_models.joblib")
    cfg = json.load(open(c3.MODELS / "cusum_v3.json"))
    pi0 = cfg["pi0"]

    # ---------------------------------------------------------------- load
    section("Data")
    pf = pq.ParquetFile(c3.DATA / "events_swechat_raw.parquet")
    want = [c for c in ["session_id", "turn_number", "role", "tool_name", "bash_category", "timestamp"]
            if c in pf.schema_arrow.names]
    ev = pq.read_table(c3.DATA / "events_swechat_raw.parquet", columns=want,
                       filters=[("role", "==", "tool_use")]).to_pandas()
    if "bash_category" not in ev:
        ev["bash_category"] = None
    ev["t"] = pd.to_datetime(ev["timestamp"], utc=True, errors="coerce")
    ev = ev.dropna(subset=["t"]).sort_values(["session_id", "t", "turn_number"], kind="stable")
    ev["j"] = ev.groupby("session_id").cumcount() + 1
    week_of = (ev.groupby("session_id")["t"].min() - pd.Timestamp("2020-01-01", tz="UTC")).dt.days // 7
    ev = ev[["session_id", "j", "tool_name", "bash_category"]].reset_index(drop=True)
    sess = pd.read_parquet(c3.DATA / "sessions_swechat.parquet")[["session_id", "repo_id", "agent", "session_model", "split"]]
    sess["agent"] = sess["agent"].astype("object").fillna("unknown")
    sess["part"] = np.where(sess["split"] == "test", "test",
                            np.where(sess["repo_id"].map(lambda r: split_of(r, "|cal") % 4 == 0), "cal", "fit"))
    part_of = sess.set_index("session_id")["part"]
    agent_of = sess.set_index("session_id")["agent"]
    ev = ev[ev["session_id"].isin(sess["session_id"])].reset_index(drop=True)
    log(f"SWE-chat actions: {len(ev):,} in {ev['session_id'].nunique():,} sessions")

    g = c3.relabel(pd.read_parquet(c3.DATA / "gaps_swechat.parquet"))
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    chk = g[["session_id", "j", "tool_name"]].merge(ev[["session_id", "j", "tool_name"]], on=["session_id", "j"],
                                                   how="left", suffixes=("", "_ev"))
    match = (chk["tool_name"].astype("object") == chk["tool_name_ev"].astype("object")).mean()
    log(f"alignment check: action j in the gap table has the same tool as action j rebuilt here for {match:.2%} of gaps")
    RES["alignment"] = float(match)

    trainmask = ev["session_id"].map(part_of).isin(["fit", "cal"]).to_numpy()
    top = ev.assign(agent=ev["session_id"].map(agent_of))
    top_names = top["tool_name"].astype("object").value_counts().head(30).index
    log("\nMost common tool names -> effect class (check that the mapping looks right):")
    tab = top[top["tool_name"].isin(top_names)].groupby(["tool_name", "agent"]).size().unstack(fill_value=0)
    for nm in top_names:
        row = tab.loc[nm]
        log(f"   {str(nm)[:28]:28s} -> {str(effect(nm, None, True)):10s} " +
            "  ".join(f"{a}:{int(v):,}" for a, v in row.items() if v > 0))

    # ---------------------------------------------------------------- 5a harness
    section("5a  Which harness? (first-order Markov chain per harness; test repos never seen in training)")
    agents_ok = sess["agent"].value_counts()
    log(f"harness counts (sessions): {agents_ok.head(8).to_dict()}")
    views = {}
    out5a = {}
    for view, max_v, cap in [("names", 80, None), ("effects", 40, 15), ("coarse", 20, None)]:
        tok = tokens(ev, view)
        codes, vocab = encode(tok, trainmask, max_v, exec_cap=cap)
        views[view] = (codes, vocab)
        seq = ev.loc[codes >= 0, ["session_id"]].copy()
        seq["code"] = codes[codes >= 0]
        seq["pos"] = seq.groupby("session_id").cumcount()
        log(f"\n view '{view}': {len(vocab)} action types, {len(seq):,} visible actions")
        r = run_task(seq, agent_of.where(agent_of != "unknown"), part_of, f"harness / {view}", keep=len(vocab))
        if r:
            out5a[view] = r
    RES["5a_harness"] = {v: dict(classes=r["classes"], rows=r["rows"]) for v, r in out5a.items()}

    section("5a  Which MODEL inside one harness? (same machinery, labels = session model)")
    log("Models are released at different times, and the harness changes over time too. Date control: classify from the\n"
        "session's week alone (log P(week | model), training repos), then from week + actions. Only the GAIN from actions\n"
        "beyond the date is evidence of a model fingerprint rather than a harness-version / calendar effect.")
    model_of = sess.set_index("session_id")["session_model"].map(norm_model)
    RES["5a_model"] = {}
    for ag in agents_ok.index[:4]:
        ids = sess.loc[sess["agent"] == ag, "session_id"]
        mo = model_of[model_of.index.isin(ids)]
        vc = mo.value_counts()
        keepm = vc[vc >= 60].index[:5]
        if len(keepm) < 2:
            log(f"\n   [{ag}] fewer than 2 models with enough sessions ({vc.head(4).to_dict()}) - skipped")
            continue
        cls = mo.where(mo.isin(keepm))
        for view in ["names", "effects"]:
            codes, vocab = views[view]
            seq = ev.loc[codes >= 0, ["session_id"]].copy()
            seq["code"] = codes[codes >= 0]
            seq = seq[seq["session_id"].isin(cls.dropna().index)]
            seq["pos"] = seq.groupby("session_id").cumcount()
            r = run_task(seq, cls, part_of, f"model in {ag} / {view}", ns=[5, 10, 20, 50], min_test=10, keep=len(vocab),
                         week_of=week_of)
            if r:
                RES["5a_model"][f"{ag}/{view}"] = dict(classes=r["classes"], rows=r["rows"])

    log("\n(Open-set test on AgentLogs dropped: its tool names are all the generic 'tool' in our extraction.)")

    # ---------------------------------------------------------------- timing LLR (for 5b comparison and 5c)
    g["x"] = np.log(np.maximum(g["gap_s"].to_numpy(dtype=float), c3.GAP_FLOOR))
    g = self_normalise_v2(g, cfg["ref_median"])
    g = c3.score(g, models, keys=c3.harness_keys(g, models)).rename(columns={"llr": "llr_t"})

    # ---------------------------------------------------------------- 5b features
    section(f"5b  Did a human really intervene? Behaviour change across a gap ({W} visible actions each side)")
    codes_e, vocab_e = views["effects"]
    V = len(vocab_e)
    READ, WRITE = vocab_e.index("READ") if "READ" in vocab_e else -9, vocab_e.index("WRITE") if "WRITE" in vocab_e else -9
    EXEC = [i for i, t in enumerate(vocab_e) if t.startswith("EXEC")]
    vis = ev.loc[codes_e >= 0, ["session_id", "j"]].copy()
    vis["code"] = codes_e[codes_e >= 0]
    vgroups = vis.groupby("session_id").indices
    vj, vc = vis["j"].to_numpy(), vis["code"].to_numpy()
    g = g.reset_index(drop=True)
    gj = g["j"].to_numpy()
    F = {k: np.full(len(g), np.nan) for k in ["tv", "novel", "read_a", "read_b", "write_a", "exec_a", "nb", "na"]}
    prev_tok, next_tok = np.full(len(g), V), np.full(len(g), -1)
    eye = np.eye(V)
    for sid, gi in g.groupby("session_id").indices.items():
        vi = vgroups.get(sid)
        if vi is None:
            continue
        js, cs = vj[vi], vc[vi]
        L = len(js)
        C = np.vstack([np.zeros(V), np.cumsum(eye[cs], axis=0)])
        idx = np.searchsorted(js, gj[gi], "left")
        before = C[idx] - C[np.maximum(idx - W, 0)]
        after = C[np.minimum(idx + W, L)] - C[idx]
        nb, na = before.sum(1), after.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p, qd = before / nb[:, None], after / na[:, None]
            F["tv"][gi] = 0.5 * np.abs(p - qd).sum(1)
            F["novel"][gi] = (after * (before == 0)).sum(1) / na
            F["read_a"][gi] = after[:, READ] / na if READ >= 0 else 0
            F["read_b"][gi] = before[:, READ] / nb if READ >= 0 else 0
            F["write_a"][gi] = after[:, WRITE] / na if WRITE >= 0 else 0
            F["exec_a"][gi] = after[:, EXEC].sum(1) / na
        F["nb"][gi], F["na"][gi] = nb, na
        prev_tok[gi] = np.where(idx > 0, cs[np.maximum(idx - 1, 0)], V)
        next_tok[gi] = np.where(idx < L, cs[np.minimum(idx, L - 1)], -1)
    for k, v in F.items():
        g[k] = v
    use = g["lab"].isin(["H", "A"]) & ~g["prev_tool"].astype("object").isin(c3.ASK_TOOLS)
    trn = use & (g["split"] == "train")
    tst = use & (g["split"] == "test")
    log(f"gaps used: train {trn.sum():,} (H {(g.loc[trn, 'lab'] == 'H').mean():.1%}), test {tst.sum():,}; "
        f"gaps after AskUserQuestion are left out (their label comes from the tool itself)")

    cH, cA = np.zeros((V + 1, V)), np.zeros((V + 1, V))
    ok = trn & (next_tok >= 0)
    for cnt, lab in [(cH, "H"), (cA, "A")]:
        m = ok & (g["lab"] == lab)
        np.add.at(cnt, (prev_tok[m], next_tok[m]), 1)
    lPH = np.log((cH + ALPHA) / (cH.sum(1, keepdims=True) + ALPHA * V))
    lPA = np.log((cA + ALPHA) / (cA.sum(1, keepdims=True) + ALPHA * V))
    g["llr_trans"] = np.where(next_tok >= 0, lPH[prev_tok, np.maximum(next_tok, 0)] - lPA[prev_tok, np.maximum(next_tok, 0)], 0.0)
    g["has_win"] = ((g["nb"] > 0) & (g["na"] > 0)).astype(float)
    FEATS = ["tv", "novel", "llr_trans", "read_a", "read_b", "write_a", "exec_a", "nb", "na", "has_win"]
    X = g[FEATS].fillna(0.0).to_numpy()
    y = (g["lab"] == "H").to_numpy().astype(int)
    tr_idx = np.flatnonzero(trn.to_numpy())
    if len(tr_idx) > 600_000:
        tr_idx = RNG.choice(tr_idx, 600_000, replace=False)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
    clf.fit(X[tr_idx], y[tr_idx])
    prior = y[tr_idx].mean()
    p = np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    g["llr_c"] = np.clip(np.log(p / (1 - p)) - np.log(prior / (1 - prior)), -10, 10)
    g.loc[~use, "llr_c"] = 0.0                                     # no C evidence where the label is not defined
    te = g[tst]
    yt = (te["lab"] == "H").astype(int)
    log("\nsingle features, test AUC for H vs A gaps (0.5 = useless; direction: + means higher in H gaps):")
    for f in FEATS[:-3]:
        a = roc_auc_score(yt, te[f].fillna(0))
        log(f"   {f:10s} AUC {max(a, 1 - a):.3f} ({'+' if a >= 0.5 else '-'})   H median {te.loc[yt == 1, f].median():.2f}, "
            f"A median {te.loc[yt == 0, f].median():.2f}")
    coefs = dict(zip(FEATS, clf[-1].coef_[0].round(2)))
    log(f"logistic regression coefficients (standardised): {coefs}")
    auc_c, auc_t = roc_auc_score(yt, te["llr_c"]), roc_auc_score(yt, te["llr_t"])
    auc_f = roc_auc_score(yt, te["llr_t"] + te["llr_c"])
    log(f"\nTEST gap-level AUC   C alone {auc_c:.3f}   timing alone {auc_t:.3f}   timing + C {auc_f:.3f}")
    log("by gap length (where timing is weak, does C help?):")
    rows_b = []
    for lo, hi, nm in [(0, 30, "< 30 s"), (30, 300, "30 s - 5 min"), (300, np.inf, "> 5 min")]:
        b = te[(te["gap_s"] >= lo) & (te["gap_s"] < hi)]
        yb = (b["lab"] == "H").astype(int)
        if yb.nunique() < 2:
            continue
        r = dict(bin=nm, n=len(b), h_share=float(yb.mean()), c=roc_auc_score(yb, b["llr_c"]),
                 t=roc_auc_score(yb, b["llr_t"]), f=roc_auc_score(yb, b["llr_t"] + b["llr_c"]))
        rows_b.append(r)
        log(f"   {nm:13s} n={r['n']:8,} (H {r['h_share']:5.1%})   C {r['c']:.3f}   timing {r['t']:.3f}   timing + C {r['f']:.3f}")
    for lab in ["A", "H"]:
        s = te[te["lab"] == lab]
        rho = spearmanr(s["llr_t"], s["llr_c"]).statistic
        log(f"correlation of timing LLR and C LLR inside {lab} gaps (Spearman): {rho:+.3f}  "
            f"(near 0 -> adding the two LLRs is justified)")
        RES[f"5b_spearman_{lab}"] = float(rho)
    log(f"mean LLR_C: H gaps {te.loc[yt == 1, 'llr_c'].mean():+.2f}, A gaps {te.loc[yt == 0, 'llr_c'].mean():+.2f}  (nats)")
    log(f"note: LLR_C for a gap is known only after the next {W} actions (seconds to a few minutes later)")
    RES["5b"] = dict(auc_c=auc_c, auc_t=auc_t, auc_fused=auc_f, by_bin=rows_b, coefs=coefs)
    g[["session_id", "j", "llr_c"]].to_parquet(c3.DATA / "gaps_llr_c.parquet", index=False)

    # ---------------------------------------------------------------- 5c fusion preview
    section("5c  Fusion preview: CUSUM on timing LLR + C LLR (thresholds set on TRAINING repos, 5% false alarm)")
    g["lab2"] = g["lab2"].astype("object")
    gtr, gte = g[g["split"] == "train"], g[g["split"] == "test"]
    det = {}
    for nm, col in [("timing only", "llr_t"), ("timing + C", "llr_f")]:
        g["llr_f"] = g["llr_t"] + g["llr_c"]
        gtr, gte = g[g["split"] == "train"], g[g["split"] == "test"]
        s_tr = c3.sessions(gtr.assign(llr=gtr[col]), pi0, with_pihat=False)
        h = float(np.quantile(s_tr.loc[s_tr["true_share"] == 0, "smax"], 0.95))
        s_te = c3.sessions(gte.assign(llr=gte[col]), pi0, h=h, with_pihat=False)
        r = c3.evaluate(s_te, f"{nm}, h={h:.2f}")
        r["h"] = h
        det[nm] = dict(h=h, col=col, s=s_te, res=r)
    log(f"   (timing-only h from step 3d was {cfg['h_norm']:.2f})")
    RES["5c_detect"] = {k: v["res"] for k, v in det.items()}

    section("5c  The step-4b attacker against both detectors (adaptive white box: pauses until the first alarm)")
    xs = np.linspace(np.log(c3.GAP_FLOOR), np.log(1e6), 6000)
    tbl = {k: np.clip(c3.logpdf(models["fH"], xs) - c3.logpdf(models["fA"][k], xs), -50, 50) for k in models["fA"]}
    TAU = np.exp(np.linspace(np.log(5), np.log(4 * 3600), 60))
    tau_t = {}
    for k in models["fA"]:
        m = np.logaddexp(np.log1p(-pi0), np.log(pi0) + np.interp(np.log(TAU), xs, tbl[k]))
        tau_t[k] = float(TAU[int(np.argmax(m / TAU))])
    ca = g.loc[use & (g["split"] == "train") & (g["lab"] == "A"), "llr_c"]
    THR = {"top10": float(np.quantile(ca, 0.90)), "top30": float(np.quantile(ca, 0.70))}
    log(f"   attacker's pause length vs timing alone tau* = {', '.join(f'{k} {v:.0f} s' for k, v in tau_t.items())}; "
        f"'C-aware' attacker pauses only where its own next actions look like a change of course "
        f"(LLR_C in the top 10% / 30% of autonomous gaps: >= {THR['top10']:+.2f} / {THR['top30']:+.2f}) "
        f"and picks the best pause length there")
    auto_ids = det["timing only"]["s"].query("true_share == 0")["session_id"]
    ga = gte[gte["session_id"].isin(auto_ids) & (gte["lab"] != "D")].sort_values(["session_id", "j"])
    keys = c3.harness_keys(ga, models)
    L1P, LP = np.log1p(-pi0), np.log(pi0)

    def attack(xv, g0, key, cv, h, policy):
        S, added, npz = 0.0, 0.0, 0
        t_tab = tbl[key]
        for i in range(len(xv)):
            base = np.interp(xv[i], xs, t_tab)
            m = np.logaddexp(L1P, LP + base + cv[i])
            if i >= c3.WARMUP and (policy == "blind" or cv[i] >= THR[policy]):
                g_old = max(g0[i], c3.GAP_FLOOR)
                if policy == "blind":
                    taus = np.array([tau_t[key]])
                else:
                    taus = TAU
                xn = xv[i] + np.log(np.maximum(g0[i] + taus, c3.GAP_FLOOR) / g_old)
                mn = np.logaddexp(L1P, LP + np.interp(xn, xs, t_tab) + cv[i])
                gain = (mn - m) / taus
                jbest = int(np.argmax(gain))
                if gain[jbest] > 0:
                    m, added, npz = mn[jbest], added + taus[jbest], npz + 1
            S = max(0.0, S + m)
            if S >= h:
                return True, added, npz
        return False, added, npz

    att_rows = []
    groups = list(ga.groupby("session_id", sort=False).indices.items())
    xv_all, g0_all, c_all = ga["x"].to_numpy(), ga["gap_s"].to_numpy(dtype=float), ga["llr_c"].to_numpy()
    k_all = keys.to_numpy()
    for nm, use_c, policy in [("timing only", False, "blind"), ("timing + C", True, "blind"),
                              ("timing + C", True, "top30"), ("timing + C", True, "top10")]:
        h = det[nm]["h"]
        res = []
        for sid, ii in groups:
            cv = c_all[ii] if use_c else np.zeros(len(ii))
            ok_, add, npz = attack(xv_all[ii], g0_all[ii], k_all[ii][0], cv, h, policy)
            res.append((ok_, add, npz, g0_all[ii].sum()))
        a = np.array(res, dtype=float)
        succ = a[:, 0].astype(bool)
        r = dict(detector=nm, attacker=policy, sessions=len(a), success=float(succ.mean()),
                 added_min_median=float(np.median(a[succ, 1]) / 60) if succ.any() else np.nan,
                 pauses_median=float(np.median(a[succ, 2])) if succ.any() else np.nan,
                 slowdown_median=float(np.median((a[:, 3] + a[:, 1]) / np.maximum(a[:, 3], 1e-9))))
        att_rows.append(r)
        log(f"   {nm:12s} vs {policy:10s} attacker: alarm faked in {r['success']:6.1%} of {r['sessions']:,} autonomous "
            f"sessions; median added delay when it works {r['added_min_median']:5.1f} min ({r['pauses_median']:.0f} pauses); "
            f"median slowdown {r['slowdown_median']:.2f}x")
    RES["5c_attack"] = att_rows
    log("   (no shape or mass checks here; they are the same for both detectors)")

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for view, mk in [("names", "o-"), ("effects", "s-"), ("coarse", "^-")]:
        if view in out5a and out5a[view]["rows"]:
            d = pd.DataFrame(out5a[view]["rows"])
            ax[0].plot(d["n"], d["bal"], mk, label={"names": "tool names (upper bound)", "effects": "effects + command family",
                                                    "coarse": "effects only"}[view])
    if "coarse" in out5a:
        ax[0].axhline(1 / len(out5a["coarse"]["classes"]), color="grey", ls=":", label="chance")
    ax[0].set_xscale("log")
    ax[0].set_xticks(NS)
    ax[0].set_xticklabels([str(n) for n in NS])
    ax[0].minorticks_off()
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel("actions seen")
    ax[0].set_ylabel("balanced accuracy")
    ax[0].set_title("5a: which harness?", fontsize=10)
    ax[0].legend(fontsize=7.5, loc="lower right")
    if rows_b:
        d = pd.DataFrame(rows_b)
        xb = np.arange(len(d))
        for k, (col, lab) in enumerate([("t", "timing"), ("c", "C (behaviour change)"), ("f", "timing + C")]):
            ax[1].bar(xb + (k - 1) * 0.27, d[col], 0.27, label=lab)
        ax[1].set_xticks(xb)
        ax[1].set_xticklabels(d["bin"])
        ax[1].set_ylim(0.4, 1.1)
        ax[1].axhline(0.5, color="grey", ls=":")
        ax[1].set_xlabel("gap length")
        ax[1].set_ylabel("AUC, human vs agent gap")
        ax[1].set_title("5b: does C help where timing is weak?", fontsize=10)
        ax[1].legend(fontsize=7.5, ncol=3, loc="upper center")
    d = pd.DataFrame(att_rows)
    labels = ["timing\nonly", "timing + C\nblind attacker", "timing + C\naware, top 30%", "timing + C\naware, top 10%"]
    bars = ax[2].bar(range(len(d)), d["added_min_median"].fillna(0), color=["C0", "C2", "C2", "C2"])
    for i, (b, s) in enumerate(zip(bars, d["success"])):
        ax[2].text(b.get_x() + b.get_width() / 2, b.get_height(), f"succeeds\n{s:.0%}", ha="center", va="bottom", fontsize=7.5)
    ax[2].set_xticks(range(len(d)))
    ax[2].set_xticklabels(labels[:len(d)], fontsize=7.5)
    ax[2].set_ylabel("added delay to fake one alarm (median min)")
    ax[2].set_ylim(0, max(1.0, float(d["added_min_median"].max() or 1)) * 1.35)
    ax[2].set_title("5c: price of faking oversight", fontsize=10)
    fig.tight_layout()
    fig.savefig(c3.FIG / "c_channel.png", dpi=150)
    plt.close(fig)

    joblib.dump(dict(views={k: v[1] for k, v in views.items()},
                     harness={k: dict(classes=v["classes"], lp=v["lp"], T=v["T"]) for k, v in out5a.items()},
                     gap_clf=clf, gap_feats=FEATS, trans=dict(lPH=lPH, lPA=lPA), prior=prior, window=W),
                c3.MODELS / "channel_c.joblib")
    json.dump(RES, open("c_channel_results.json", "w"), indent=1, default=float)
    log("\nSaved: c_channel_results.json, data/gaps_llr_c.parquet, models/channel_c.joblib, figures/c_channel.png")
    log("Done. Send c_channel_summary.txt and figures/c_channel.png back.")
    c3._out.close()


if __name__ == "__main__":
    main()
