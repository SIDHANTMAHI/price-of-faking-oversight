"""Step 5d - better harness / model identification by fusing more passive signals.

Ideas from the literature, using only data we already have:
  * harness mechanics (Say Shibboleth): does the harness run tool calls in PARALLEL batches?
    -> each visible action gets a flag "started within 50 ms of the previous action"
  * timing (Known By Their Actions; MARK): every harness / model has its own gap rhythm. Per class, a
    histogram of log action-to-action gaps (40 bins, 10 ms .. 1 day) fitted on training repos
  * verbosity: tokens the model writes per assistant turn (API / billing metadata, no content)
  * date (for model identification): log P(week | model)

Fusion = product of experts with learned exponents:
    score_k(n) = sum_c  w_c * LL_{c,k}(first n actions),     P(k | data) = softmax_k score_k
The weights w_c >= 0 are fitted on held-out TRAINING repos (this also calibrates the probabilities);
everything is reported on TEST repos.

Observer settings (what the defender can see):
    S1 effects log            E   = effects, EP = effects + parallel flag
    S2 + timestamps           EP + T
    S3 + API metadata         EP + T + K   (K = tokens per turn)
Needs: data/events_swechat_raw.parquet, data/sessions_swechat.parquet, 03c_improve.py
Run:     uv run python 05d_harness.py
Outputs: harness_v2_summary.txt (send back), figures/c_harness_v2.png (send back), harness_v2_results.json
"""
import hashlib
import importlib.util
import json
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
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("c3", Path(__file__).with_name("03c_improve.py"))
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)
c3._out = open("harness_v2_summary.txt", "w")
log, section = c3.log, c3.section
RNG = np.random.default_rng(55)
RES = {}
NS = [1, 2, 3, 5, 10, 20, 50]
ALPHA = 0.5
PAR_S = 0.05
TBINS = 40
INTERNAL = {"todowrite", "todoread", "update_plan", "think", "exitplanmode", "enterplanmode", "askuserquestion",
            "task", "agent", "subagent", "subagent_wait", "taskoutput", "report_progress", "killshell", "killbash",
            "bashoutput", "skill", "slashcommand", "taskcreate", "taskupdate", "tasklist", "taskget", "todo",
            "toolsearch", "wait", "wait_agent", "sendmessage", "taskstop", "teamcreate", "teamdelete"}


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


def md5i(s):
    return int(hashlib.md5(str(s).encode()).hexdigest(), 16)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def fit_weights(blocks, y):
    """blocks: list of (m x K) log-likelihood arrays. Minimise mean log loss over w >= 0."""
    B = np.stack(blocks)                                       # C x m x K

    def f(w):
        z = np.tensordot(w, B, axes=1)
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        return float(np.mean(lse - z[np.arange(len(y)), y]))

    best = None
    for w0 in [np.full(len(blocks), 0.3), np.full(len(blocks), 1.0)]:
        r = minimize(f, w0, method="L-BFGS-B", bounds=[(0, 20)] * len(blocks))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def cum_at(points, events, cols, on, by="session_id"):
    """For each prefix point, the cumulative per-class log-likelihood of the events up to it (merge_asof)."""
    if events is None or len(events) == 0:
        return np.zeros((len(points), len(cols)))
    ev = events.sort_values(on)
    pt = points[[by, on, "pid"]].sort_values(on)
    m = pd.merge_asof(pt, ev[[by, on] + cols], on=on, by=by, direction="backward")
    m = m.set_index("pid").loc[points["pid"]]
    return m[cols].fillna(0.0).to_numpy()


def main():
    section("Data")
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
    sess = pd.read_parquet(c3.DATA / "sessions_swechat.parquet")[["session_id", "repo_id", "agent", "session_model", "split"]]
    sess["agent"] = sess["agent"].astype("object")
    sess["part"] = np.where(sess["split"] == "test", "test",
                            np.where(sess["repo_id"].map(lambda r: md5i(str(r) + "|cal") % 4 == 0), "cal", "fit"))
    ev = ev[ev["session_id"].isin(sess["session_id"])]
    part_of = sess.set_index("session_id")["part"]
    agent_of = sess.set_index("session_id")["agent"]

    acts = ev[ev["role"] == "tool_use"].copy()
    acts["j"] = acts.groupby("session_id").cumcount() + 1
    acts["gap_s"] = acts.groupby("session_id")["t"].diff().dt.total_seconds()
    acts["par"] = (acts["gap_s"] <= PAR_S).astype(int)
    pairs = acts[["tool_name", "bash_category"]].astype("object").drop_duplicates()
    pairs["tok"] = [effect(a, b) for a, b in zip(pairs["tool_name"], pairs["bash_category"])]
    acts["tok"] = (acts[["tool_name", "bash_category"]].astype("object")
                   .merge(pairs, on=["tool_name", "bash_category"], how="left")["tok"].to_numpy())
    trainm = acts["session_id"].map(part_of).isin(["fit", "cal"])
    ex = acts.loc[trainm & acts["tok"].str.startswith("EXEC:", na=False), "tok"].value_counts()
    acts.loc[acts["tok"].isin(set(ex.index[15:])), "tok"] = "EXEC:other"
    vc = acts.loc[trainm & acts["tok"].notna(), "tok"].value_counts()
    vocab = list(vc.index[:40]) + ["<other>"]
    vid = {t: i for i, t in enumerate(vocab)}
    acts["code"] = [vid.get(t, len(vocab) - 1) if isinstance(t, str) else -1 for t in acts["tok"]]
    V = len(vocab)
    vis = acts[acts["code"] >= 0].copy()
    vis["n"] = vis.groupby("session_id").cumcount() + 1
    vis["code2"] = vis["code"] * 2 + vis["par"]
    asst = ev[(ev["role"] == "assistant") & ev["output_tokens"].notna()].copy()
    asst["bin"] = np.clip(np.floor(np.log2(1 + asst["output_tokens"].astype(float))), 0, 15).astype(int)
    log(f"actions {len(acts):,} (visible {len(vis):,}); assistant turns with token counts {len(asst):,}")

    section("Coverage: sessions per harness in SWE-chat vs sessions with timestamped tool calls in our extract")
    have = set(acts["session_id"])
    for ag, n_all in sess["agent"].value_counts().head(10).items():
        ids = sess.loc[sess["agent"] == ag, "session_id"]
        log(f"   {str(ag)[:14]:14s} {n_all:6,} sessions, {ids.isin(have).sum():6,} with timestamped tool calls")

    section("What differs between harnesses (training repos)")
    d = vis.assign(agent=vis["session_id"].map(agent_of))
    d = d[d["session_id"].map(part_of) != "test"]
    a2 = asst.assign(agent=asst["session_id"].map(agent_of))
    g2 = acts.assign(agent=acts["session_id"].map(agent_of))
    for ag in d["agent"].value_counts().index[:8]:
        gg = g2.loc[(g2["agent"] == ag) & (g2["gap_s"] > 0), "gap_s"]
        tk = a2.loc[a2["agent"] == ag, "output_tokens"].astype(float)
        log(f"   {str(ag)[:14]:14s} sessions {d.loc[d['agent'] == ag, 'session_id'].nunique():6,}  "
            f"parallel-batched actions {d.loc[d['agent'] == ag, 'par'].mean():6.1%}  "
            f"median gap {gg.median() if len(gg) else np.nan:6.1f} s  "
            f"median output tokens/turn {tk.median() if len(tk) else np.nan:7.0f}")

    def run(task, cls_of, comps, ns=NS, min_test=20, week_of=None, base=None):
        """comps: dict name -> list of component keys. Returns rows."""
        cls_of = cls_of.dropna()
        S = sess[sess["session_id"].isin(cls_of.index) & sess["session_id"].isin(vis["session_id"])].copy()
        S["cls"] = S["session_id"].map(cls_of)
        ok = [c for c in sorted(S["cls"].unique())
              if (S.query("cls == @c and part == 'test'").shape[0] >= min_test
                  and S.query("cls == @c and part != 'test'").shape[0] >= 3 * min_test)]
        if len(ok) < 2:
            log(f"\n   [{task}] fewer than 2 classes with enough sessions - skipped")
            return None
        S = S[S["cls"].isin(ok)]
        cid = {c: i for i, c in enumerate(ok)}
        K = len(ok)
        cols = [f"k{i}" for i in range(K)]
        kof = S.set_index("session_id")["cls"].map(cid)
        pof = S.set_index("session_id")["part"]
        log(f"\n   [{task}] classes: " + ", ".join(f"{c} (fit {(S.cls.eq(c) & S.part.eq('fit')).sum()}, "
                                                 f"test {(S.cls.eq(c) & S.part.eq('test')).sum()})" for c in ok))
        v = vis[vis["session_id"].isin(S["session_id"])].copy()
        v["k"], v["part"] = v["session_id"].map(kof), v["session_id"].map(pof)
        LL = {}
        for key, col, size in [("E", "code", V), ("EP", "code2", 2 * V)]:
            prev = v.groupby("session_id")[col].shift().fillna(size).astype(int).to_numpy()
            nxt = v[col].to_numpy()
            fm = (v["part"] == "fit").to_numpy()
            cnt = np.zeros((K, size + 1, size))
            np.add.at(cnt, (v["k"].to_numpy()[fm], prev[fm], nxt[fm]), 1)
            lp = np.log((cnt + ALPHA) / (cnt.sum(2, keepdims=True) + ALPHA * size))
            ll = pd.DataFrame(lp[:, prev, nxt].T, columns=cols, index=v.index).groupby(v["session_id"]).cumsum()
            LL[key] = ll
        pts = v[v["n"].isin(ns)][["session_id", "n", "j", "t", "k", "part"]].reset_index(drop=True)
        pts["pid"] = np.arange(len(pts))
        blocks = {}
        for key in ["E", "EP"]:
            blocks[key] = LL[key].loc[v.index[v["n"].isin(ns)]].to_numpy()
        # timing: per-class histogram of log action-to-action gaps (40 bins, 10 ms .. 1 day), fitted on fit repos
        ga = acts[acts["session_id"].isin(S["session_id"]) & (acts["gap_s"] >= 0)].copy()
        x = np.log(np.maximum(ga["gap_s"].to_numpy(dtype=float), 0.01))
        tb = np.clip(((x - np.log(0.01)) / (np.log(86400) - np.log(0.01)) * TBINS).astype(int), 0, TBINS - 1)
        gk, gp = ga["session_id"].map(kof).to_numpy(), ga["session_id"].map(pof).to_numpy()
        cnt_t = np.zeros((K, TBINS))
        np.add.at(cnt_t, (gk[gp == "fit"], tb[gp == "fit"]), 1)
        lpt = np.log((cnt_t + ALPHA) / (cnt_t.sum(1, keepdims=True) + TBINS * ALPHA))
        tdf = pd.DataFrame(lpt[:, tb].T, columns=cols, index=ga.index).groupby(ga["session_id"]).cumsum()
        tdf["session_id"], tdf["j"] = ga["session_id"], ga["j"]
        blocks["T"] = cum_at(pts, tdf, cols, on="j")
        # verbosity: categorical distribution of log2 output tokens per class
        a = asst[asst["session_id"].isin(S["session_id"])].copy()
        a["k"], a["part"] = a["session_id"].map(kof), a["session_id"].map(pof)
        cnt = np.zeros((K, 16))
        fm = a["part"] == "fit"
        np.add.at(cnt, (a.loc[fm, "k"].to_numpy(), a.loc[fm, "bin"].to_numpy()), 1)
        lpk = np.log((cnt + ALPHA) / (cnt.sum(1, keepdims=True) + 16 * ALPHA))
        kdf = pd.DataFrame(lpk[:, a["bin"].to_numpy()].T, columns=cols, index=a.index).groupby(a["session_id"]).cumsum()
        kdf["session_id"], kdf["t"] = a["session_id"], a["t"]
        blocks["K"] = cum_at(pts, kdf, cols, on="t")
        if week_of is not None:
            wk = pts["session_id"].map(week_of)
            tr = S[S["part"] != "test"]
            weeks = np.sort(S["session_id"].map(week_of).unique())
            wid = {w: i for i, w in enumerate(weeks)}
            cw = np.zeros((K, len(weeks)))
            np.add.at(cw, (tr["cls"].map(cid).to_numpy(), tr["session_id"].map(week_of).map(wid).to_numpy()), 1)
            lw = np.log((cw + ALPHA) / (cw.sum(1, keepdims=True) + ALPHA * len(weeks)))
            blocks["D"] = lw[:, wk.map(wid).to_numpy()].T
        y = pts["k"].to_numpy().astype(int)
        rows = []
        for n in ns:
            at = (pts["n"] == n).to_numpy()
            cal, te = at & (pts["part"] == "cal").to_numpy(), at & (pts["part"] == "test").to_numpy()
            if te.sum() < 2 * K or cal.sum() < 2 * K:
                continue
            line = []
            res = {}
            for name, keys in comps.items():
                w = fit_weights([blocks[k][cal] for k in keys], y[cal])
                z = sum(wi * blocks[k][te] for wi, k in zip(w, keys))
                p = softmax(z)
                r = dict(n=n, config=name, bal=float(balanced_accuracy_score(y[te], p.argmax(1))), ece=float(ece(p, y[te])),
                         w=dict(zip(keys, np.round(w, 2))), n_test=int(te.sum()))
                res[name] = (r, p)
                if base is not None and name != base:
                    pb = res[base][1].argmax(1)
                    pa = p.argmax(1)
                    yt = y[te]
                    boot = []
                    for _ in range(200):
                        bi = RNG.integers(0, len(yt), len(yt))
                        if len(np.unique(yt[bi])) == K:
                            boot.append(balanced_accuracy_score(yt[bi], pa[bi]) - balanced_accuracy_score(yt[bi], pb[bi]))
                    r["gain"] = r["bal"] - res[base][0]["bal"]
                    r["gain_ci"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
                rows.append(r)
                line.append(f"{name} {r['bal']:5.1%}" + (f" ({r['gain']:+.1%} [{r['gain_ci'][0]:+.1%},{r['gain_ci'][1]:+.1%}])"
                                                        if "gain" in r else ""))
            log(f"      n={n:3d} ({int(te.sum()):,} test sessions):  " + "  |  ".join(line))
            if n in (10, 50):
                best = max(res, key=lambda k: res[k][0]["bal"])
                r, p = res[best]
                log(f"         best = {best}; weights {r['w']}; calibration error {r['ece']:.1%}")
                cm = pd.crosstab(pd.Series([ok[i] for i in y[te]], name="true"),
                                 pd.Series([ok[i] for i in p.argmax(1)], name="pred"), normalize="index")
                log("\n".join("            " + s for s in cm.round(2).to_string().splitlines()))
        return dict(classes=ok, rows=rows)

    section("Harness identification by observer setting (balanced accuracy on TEST repos; chance = 1/classes)")
    comps_h = {"E": ["E"], "EP": ["EP"], "T": ["T"], "K": ["K"], "EP+T": ["EP", "T"], "EP+T+K": ["EP", "T", "K"]}
    rh = run("harness", agent_of.where(agent_of.notna() & (agent_of != "unknown")), comps_h)
    RES["harness"] = rh

    section("Model identification inside a harness, with the date control (gain vs date alone, 95% bootstrap CI)")
    week_of = (ev.groupby("session_id")["t"].min() - pd.Timestamp("2020-01-01", tz="UTC")).dt.days // 7
    import re
    def norm_model(m):
        s = _clean(m).lower()
        s = re.sub(r"\[.*?\]", "", s)
        s = re.sub(r"[-@_]?\d{8}$", "", s)
        return s.strip() or None
    model_of = sess.set_index("session_id")["session_model"].map(norm_model)
    RES["model"] = {}
    comps_m = {"D": ["D"], "D+EP": ["D", "EP"], "D+T": ["D", "T"], "D+K": ["D", "K"], "D+EP+T+K": ["D", "EP", "T", "K"]}
    for ag in sess["agent"].value_counts().index[:4]:
        ids = sess.loc[sess["agent"] == ag, "session_id"]
        mo = model_of[model_of.index.isin(ids)]
        vcm = mo.value_counts()
        keepm = vcm[vcm >= 60].index[:5]
        if len(keepm) < 2:
            continue
        r = run(f"model in {ag}", mo.where(mo.isin(keepm)), comps_m, ns=[5, 10, 20, 50], min_test=10,
                week_of=week_of, base="D")
        if r:
            RES["model"][ag] = r

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if rh:
        d = pd.DataFrame(rh["rows"])
        for name, mk in [("E", "s--"), ("EP", "s-"), ("T", "d-"), ("K", "x-"), ("EP+T", "o-"), ("EP+T+K", "^-")]:
            s = d[d["config"] == name]
            ax[0].plot(s["n"], s["bal"], mk, label={"E": "effects", "EP": "effects + parallel", "T": "timing",
                                                    "K": "tokens per turn", "EP+T": "effects + parallel + timing",
                                                    "EP+T+K": "+ tokens per turn"}[name])
        ax[0].axhline(1 / len(rh["classes"]), color="grey", ls=":", label="chance")
        ax[0].set_xscale("log")
        ax[0].set_xticks(NS)
        ax[0].set_xticklabels([str(n) for n in NS])
        ax[0].minorticks_off()
        ax[0].set_ylim(0, 1)
        ax[0].set_xlabel("actions seen")
        ax[0].set_ylabel("balanced accuracy")
        ax[0].set_title(f"Harness ({', '.join(rh['classes'])})", fontsize=10)
        ax[0].legend(fontsize=7, loc="lower right")
    lab, val, lo, hi = [], [], [], []
    for ag, r in RES["model"].items():
        d = pd.DataFrame(r["rows"])
        for name in ["D+EP", "D+T", "D+K", "D+EP+T+K"]:
            s = d[(d["config"] == name) & (d["n"] == 20)]
            if len(s):
                lab.append(f"{name}\n({ag})")
                val.append(s["gain"].iloc[0])
                lo.append(s["gain"].iloc[0] - s["gain_ci"].iloc[0][0])
                hi.append(s["gain_ci"].iloc[0][1] - s["gain"].iloc[0])
    if lab:
        ax[1].bar(range(len(lab)), val, yerr=[lo, hi], capsize=3, color="C2")
        ax[1].axhline(0, color="black", lw=0.8)
        ax[1].set_xticks(range(len(lab)))
        ax[1].set_xticklabels(lab, fontsize=6.5)
        ax[1].set_ylabel("gain in balanced accuracy\nover the date alone (n=20)")
        ax[1].set_title("Model: what the signals add beyond the date", fontsize=10)
    fig.tight_layout()
    fig.savefig(c3.FIG / "c_harness_v2.png", dpi=150)
    plt.close(fig)
    json.dump(RES, open("harness_v2_results.json", "w"), indent=1, default=str)
    log("\nSaved: harness_v2_results.json, figures/c_harness_v2.png")
    log("Done. Send harness_v2_summary.txt and figures/c_harness_v2.png back.")
    c3._out.close()


if __name__ == "__main__":
    main()
