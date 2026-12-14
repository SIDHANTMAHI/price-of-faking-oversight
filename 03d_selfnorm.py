"""Step 3d - robust own-rhythm normalisation, collusion.wiki parser, conformal swap check.

Own-rhythm normalisation v2 (fixes the SWE-chat breakage of 3c):
    rhythm  = running median of the agent's own past log-gaps, using only gaps >= 1 s
              (near-zero gaps are parallel tool calls and say nothing about thinking speed)
    x'      = x - max(0, rhythm - training median of A)          (one-sided: only slow agents are adjusted)
Fast agents are already handled by the per-harness f_A, so they are left alone.

Needs 03c_improve.py in the same folder (functions are reused from it).
Run:     uv run python 03d_selfnorm.py
Outputs: selfnorm_summary.txt (send back), models/cusum_v3.json
"""
import gzip
import importlib.util
import json
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

spec = importlib.util.spec_from_file_location("c3", Path(__file__).with_name("03c_improve.py"))
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)
import sys as _sys
c3._out = open("selfnorm_summary_collusion.txt" if "collusion" in _sys.argv[1:] else "selfnorm_summary.txt", "w")
log, section, q, wilson = c3.log, c3.section, c3.q, c3.wilson
RES = {}
MIN_THINK_S = 1.0
REVISIONS_URL = "https://collusion.wiki/explorer/download/revisions.jsonl.gz"
EVENTS_URL = c3.COLLUSION_URL


def self_normalise_v2(g, ref_median, warmup=c3.WARMUP):
    g = g.sort_values(["session_id", "j"]).copy()
    y = g["x"].where(g["gap_s"].astype(float) >= MIN_THINK_S)           # only "thinking" gaps set the rhythm
    grp = y.groupby(g["session_id"])
    run = grp.transform(lambda s: s.expanding().median().shift(1))
    cnt = grp.transform(lambda s: s.notna().cumsum().shift(1)).fillna(0)
    shift = np.where(cnt >= warmup, np.maximum(0.0, run - ref_median), 0.0)
    g["x"] = g["x"] - np.nan_to_num(shift)
    g["shift"] = np.nan_to_num(shift)
    return g


def h_from_train(g_tr, pi0):
    s = c3.sessions(g_tr, pi0, with_pihat=False)
    return float(np.quantile(s.loc[s["true_share"] == 0, "smax"], 1 - c3.FA_TARGET))


def mythos_gaps():
    path = c3.RAW / "mythos5_transcript.jsonl"
    if not path.exists():
        urllib.request.urlretrieve(c3.MYTHOS_URL, path)
    recs = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.DataFrame([r for r in recs if r.get("record") == "message"])
    df["idx"] = df["index"].astype(int)
    df["t"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    acts = df[df["type"] == "ToolMessage"].sort_values("idx")
    g = pd.DataFrame({"session_id": "mythos5", "j": np.arange(len(acts)), "t": acts["t"].reset_index(drop=True),
                      "gap_s": acts["t"].diff().dt.total_seconds().reset_index(drop=True)}).dropna()
    g = g[g["gap_s"] >= 0].copy()
    g["lab"], g["lab2"] = "A", "A"
    g["x"] = np.log(np.maximum(g["gap_s"], c3.GAP_FLOOR))
    return g


def collusion_gaps():
    """Return per-actor edit gaps from collusion.wiki, or None. Tries revisions (names), then events (ip16)."""
    out = None
    for url, fname in [(REVISIONS_URL, "collusion_revisions.jsonl.gz"), (EVENTS_URL, "collusion_events.jsonl.gz")]:
        path = c3.RAW / fname
        try:
            if not path.exists():
                urllib.request.urlretrieve(url, path)
            rows = [json.loads(l) for l in gzip.open(path, "rt") if l.strip()]
        except Exception as e:
            log(f"   {fname}: could not download or read ({type(e).__name__}: {e})")
            continue
        df = pd.DataFrame(rows)
        log(f"   {fname}: rows {len(df):,}; fields {list(df.columns)[:25]}")
        first = {k: (str(v)[:80]) for k, v in rows[0].items()}
        log(f"   first row (truncated): {first}")
        tcol = next((c for c in df.columns if c.lower() in {"time", "timestamp", "ts", "date", "datetime",
                                                             "saved_at", "created_at", "success_time"}), None)
        # the editing agent: prefer exact field names; in revisions 'label' is the agent, 'name' is the PAGE name
        ncol = next((c for c in ["label", "user", "username", "author", "editor", "agent", "agent_name"]
                     if c in df.columns), None)
        if ncol is None and "ip16" in df.columns:
            ncol = "ip16"
            log("   no name field; grouping by ip16 (first two IP octets) - a coarse stand-in for one actor")
        if "event_type" in df.columns:
            log(f"   event types: {df['event_type'].value_counts().to_dict()}")
            df = df[df["event_type"].astype(str).str.contains("save", case=False, na=False)]
        if tcol is None or ncol is None:
            log(f"   time column {tcol}, actor column {ncol}: not usable, trying next file")
            continue
        df["t"] = pd.to_datetime(df[tcol], utc=True, errors="coerce")
        g = df.dropna(subset=["t"]).sort_values([ncol, "t"]).copy()
        g["session_id"] = g[ncol].astype(str)
        g["gap_s"] = g.groupby("session_id")["t"].diff().dt.total_seconds()
        g = g.dropna(subset=["gap_s"])
        g = g[g["gap_s"] >= 0].copy()
        g["j"] = g.groupby("session_id").cumcount()
        g["lab"], g["lab2"] = "A", "A"
        g["x"] = np.log(np.maximum(g["gap_s"], c3.GAP_FLOOR))
        log(f"   using time={tcol}, actor={ncol}; actors {g['session_id'].nunique():,}; "
            f"gaps (s) {q(g['gap_s'], (0.05, 0.25, 0.5, 0.75, 0.95))}")
        out = g
        break
    return out


def collusion_only(models, pi0, h_raw, h_n, ref):
    section("collusion.wiki (agents behind the Hugging Face incident) - grouped by editing agent")
    cg = collusion_gaps()
    if cg is None:
        return None
    per = cg.groupby("session_id").size()
    log(f"   agents with >= {c3.MIN_GAPS} gaps: {(per >= c3.MIN_GAPS).sum():,}; edits per agent {q(per, (0.5, 0.9, 0.99))}")
    big = per[per >= c3.MIN_GAPS].index
    log(f"   their gaps (s): {q(cg[cg['session_id'].isin(big)]['gap_s'], (0.05, 0.25, 0.5, 0.75, 0.95))}")
    if len(big) == 0:
        return cg
    for name, gg, hh in [("raw", cg, h_raw), ("normalised v2", self_normalise_v2(cg, ref), h_n)]:
        s = c3.sessions(c3.score(gg, models, one_second=(name == "raw")), pi0, h=hh)
        log(f"   {name}: called human-steered {s['alarm'].mean():.1%} of {len(s):,} agents; pi_hat {q(s['pi_hat'], (0.5, 0.9))}")
        RES[f"collusion_{name}"] = dict(n=len(s), alarm=float(s["alarm"].mean()))
    log("   caution: a wiki sees only the slice of each agent's actions that touch it (thinning); see the report")
    return cg


# ---------------------------------------------------------------- schedule and daily-rhythm tests
DAY = 86400.0


def rayleigh_max_adaptive(times, tmin=10.0, tmax=6 * 3600.0, max_bins=2 ** 20):
    """Clock-locking statistic (as in step 3), with the bin width growing for long spans."""
    t = np.sort(np.asarray(times, dtype=float))
    t = t - t[0]
    span = max(t[-1], 1.0)
    bin_ = max(0.5, 4 * span / max_bins)
    nb = int(2 ** np.ceil(np.log2(4 * span / bin_)))
    x = np.bincount(np.minimum((t / bin_).astype(int), nb - 1), minlength=nb)
    F = np.fft.rfft(x)
    f = np.fft.rfftfreq(nb, d=bin_)
    band = (f >= max(1 / tmax, 3 / span)) & (f <= min(1 / tmin, 1 / (4 * bin_)))
    if not band.any():
        return 0.0, float("nan")
    z = np.abs(F[band]) ** 2 / len(t)
    k = int(z.argmax())
    return float(z[k]), float(1 / f[band][k])


def clock_lock_p(times, n_perm=49, rng=np.random.default_rng(1)):
    t = np.sort(np.asarray(times, dtype=float))
    gaps = np.diff(t)
    z0, T0 = rayleigh_max_adaptive(t)
    null = [rayleigh_max_adaptive(np.concatenate([[0.0], np.cumsum(rng.permutation(gaps))]))[0] for _ in range(n_perm)]
    return (1 + sum(v >= z0 for v in null)) / (n_perm + 1), T0


def daily_rhythm(times):
    """Rayleigh test on time of day (UTC) and the longest empty arc of the day.
    Humans sleep: activity bunches into part of the day and leaves a long empty arc. Agents can run at any hour."""
    ph = 2 * np.pi * (np.asarray(times, dtype=float) % DAY) / DAY
    n = len(ph)
    Rn = np.abs(np.exp(1j * ph).sum())
    p = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - Rn * Rn)) - (1 + 2 * n)))   # Zar's approximation
    hrs = np.sort(ph) / (2 * np.pi) * 24
    arcs = np.diff(np.concatenate([hrs, [hrs[0] + 24]]))
    return min(p, 1.0), float(arcs.max()), Rn / n


_ARC_NULL = {}


def empty_arc_p(n, arc, sims=2000, rng=np.random.default_rng(2)):
    """P(longest empty arc >= arc) for n uniformly random times of day."""
    if n not in _ARC_NULL:
        u = np.sort(rng.random((sims, n)) * 24, axis=1)
        a = np.diff(np.concatenate([u, u[:, :1] + 24], axis=1), axis=1).max(axis=1)
        _ARC_NULL[n] = np.sort(a)
    null = _ARC_NULL[n]
    return float((1 + (null >= arc).sum()) / (len(null) + 1))


def actor_schedule_table(times_by_actor, min_events=20, min_days=3.0, label=""):
    rows = []
    for actor, t in times_by_actor.items():
        t = np.sort(np.asarray(t, dtype=float))
        if len(t) < min_events:
            continue
        span_days = (t[-1] - t[0]) / DAY
        p_clock, T = clock_lock_p(t)
        row = dict(actor=actor, n=len(t), span_days=span_days, p_clock=p_clock, period_s=T)
        if span_days >= min_days:
            p_day, arc, r = daily_rhythm(t)
            row.update(p_day=p_day, empty_arc_h=arc, R_day=r, p_arc=empty_arc_p(min(len(t), 400), arc))
        rows.append(row)
    d = pd.DataFrame(rows)
    if len(d) == 0:
        log(f"   {label}: no actor with >= {min_events} events")
        return d
    log(f"   {label}: actors {len(d):,}; events per actor {q(d['n'], (0.5, 0.9))}; span (days) {q(d['span_days'], (0.5, 0.9))}")
    log(f"      clock-locked (cron-like) at p<=0.05: {(d['p_clock'] <= 0.05).mean():.1%}; "
        f"typical period of those: {q(d.loc[d['p_clock'] <= 0.05, 'period_s'], (0.25, 0.5, 0.75))} s")
    dd = d.dropna(subset=["p_day"]) if "p_day" in d else pd.DataFrame()
    if len(dd):
        log(f"      spanning >= {min_days:.0f} days: {len(dd):,}; daily rhythm (Rayleigh p<=0.05): {(dd['p_day'] <= 0.05).mean():.1%}; "
            f"longest empty arc of the day (h) {q(dd['empty_arc_h'], (0.25, 0.5, 0.75))}; "
            f"empty arc longer than chance (p<=0.05): {(dd['p_arc'] <= 0.05).mean():.1%}")
    else:
        log(f"      no actor spans >= {min_days:.0f} days, daily-rhythm test not possible")
    return d


def human_baseline():
    """SWE-chat developers: their prompt times across all their sessions (multi-day)."""
    ev_path = c3.DATA / "events_swechat_raw.parquet"
    ses_path = c3.RAW / "swechat" / "sessions.parquet"
    if not ev_path.exists() or not ses_path.exists():
        log("   human baseline: SWE-chat files missing, skipped")
        return None
    import pyarrow.parquet as pq
    ev = pq.read_table(ev_path, columns=["session_id", "role", "timestamp"]).to_pandas()
    ev = ev[ev["role"] == "user"]
    ses = pq.read_table(ses_path, columns=["session_id", "user_id"]).to_pandas()
    ev = ev.merge(ses, on="session_id", how="inner").dropna(subset=["user_id"])
    t = (pd.to_datetime(ev["timestamp"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    by = {u: g.to_numpy() for u, g in t.groupby(ev["user_id"])}
    ok = [u for u, v in by.items() if len(v) >= 20 and (v.max() - v.min()) >= 3 * DAY]
    rng = np.random.default_rng(5)
    keep = set(rng.choice(ok, min(150, len(ok)), replace=False)) if ok else set()
    log(f"   developers with >= 20 prompts over >= 3 days: {len(ok):,} (testing a random {len(keep)})")
    return actor_schedule_table({u: by[u] for u in keep}, label="SWE-chat developers (human prompts)")


def schedule_section(cg):
    section("Schedules vs humans: clock-locking and daily rhythm (same tests on agents and on humans)")
    log("   Humans sleep, so their activity bunches into part of the day (daily rhythm, long empty arc).")
    log("   Scheduled agents act on a clock (clock-locking) and/or at any hour (no empty arc).")
    tsec = (pd.to_datetime(cg["t"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    agents = {a: g.to_numpy() for a, g in tsec.groupby(cg["session_id"])}
    d_ag = actor_schedule_table(agents, label="collusion.wiki agents (edit times)")
    d_hu = human_baseline()
    RES["schedule_agents"] = d_ag.describe().to_dict() if len(d_ag) else {}
    if d_hu is not None and len(d_hu):
        RES["schedule_humans"] = d_hu.describe().to_dict()
    log("   reading: if agents lack the human daily rhythm (or are clock-locked) while developers show it,")
    log("   these signals separate scheduled agents from humans where pause length alone fails.")


def main():
    import sys
    if "collusion" in sys.argv[1:]:
        models = joblib.load(c3.MODELS / "timing_models.joblib")
        v3 = json.load(open(c3.MODELS / "cusum_v3.json"))
        cg = collusion_only(models, v3["pi0"], v3["h_raw"], v3["h_norm"], v3["ref_median"])
        if cg is not None:
            schedule_section(cg)
        json.dump(RES, open("selfnorm_results_collusion.json", "w"), indent=1, default=str)
        log("\nDone. Send selfnorm_summary_collusion.txt back.")
        c3._out.close()
        return
    models = joblib.load(c3.MODELS / "timing_models.joblib")
    cfg = json.load(open(c3.MODELS / "cusum_v2.json"))
    pi0, h_raw, ref = cfg["pi0"], cfg["h"], cfg["ref_median"]
    g = c3.relabel(pd.read_parquet(c3.DATA / "gaps_swechat.parquet"))
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    log(f"pi0 = {pi0:.3f}; raw h = {h_raw:.2f}; reference A median = {np.exp(ref):.1f} s")

    section("Own-rhythm normalisation v2 on SWE-chat (h re-set on train)")
    gn = self_normalise_v2(g, ref)
    log(f"   gaps adjusted at all: {(gn['shift'] > 0).mean():.1%}; sessions with any adjustment: "
        f"{gn.groupby('session_id')['shift'].max().gt(0).mean():.1%}")
    gn = c3.score(gn, models, keys=c3.harness_keys(gn, models))
    h_n = h_from_train(gn[gn["split"] == "train"], pi0)
    s_raw = c3.sessions(c3.score(g[g["split"] == "test"], models, keys=c3.harness_keys(g[g["split"] == "test"], models)),
                        pi0, h=h_raw)
    s_n = c3.sessions(gn[gn["split"] == "test"], pi0, h=h_n)
    RES["raw"] = c3.evaluate(s_raw, f"raw, h={h_raw:.2f}")
    RES["norm"] = c3.evaluate(s_n, f"normalised v2, h={h_n:.2f}")
    for name, s in [("raw", s_raw), ("normalised v2", s_n)]:
        log(f"   Spearman rho(pi_hat, truth) {name}: {stats.spearmanr(s['pi_hat'], s['true_share']).statistic:.3f}")

    section("Real autonomous agents: false alarms (want low) - raw vs normalised v2")
    pa = c3.DATA / "gaps_agentlogs.parquet"
    if pa.exists():
        x = c3.relabel(pd.read_parquet(pa))
        for name, xx, hh, one_s in [("raw", x, h_raw, True), ("normalised v2", self_normalise_v2(x, ref), h_n, False)]:
            sa = c3.sessions(c3.score(xx, models, one_second=one_s), pi0, h=hh, with_pihat=False)
            a = sa[sa["true_share"] == 0]
            k = int(a["alarm"].sum())
            ci = wilson(k, len(a))
            log(f"   AgentLogs {name}: false alarm {k / max(1, len(a)):.1%} ({ci[0]:.1%}-{ci[1]:.1%}, n={len(a):,})")
            RES[f"agentlogs_{name}"] = k / max(1, len(a))
    mg = mythos_gaps()
    for name, gg, hh in [("raw", mg, h_raw), ("normalised v2", self_normalise_v2(mg, ref), h_n)]:
        r = c3.sessions(c3.score(gg, models), pi0, h=hh).iloc[0]
        log(f"   Mythos 5 {name}: pi_hat {r['pi_hat']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]; "
            f"alarm {'YES at gap ' + str(r['alarm_idx']) if r['alarm'] else 'no'}")
        RES[f"mythos_{name}"] = dict(pi_hat=float(r["pi_hat"]), alarm=bool(r["alarm"]))

    section("collusion.wiki (agents behind the Hugging Face incident)")
    cg = collusion_gaps()
    if cg is not None:
        per = cg.groupby("session_id").size()
        log(f"   actors with >= {c3.MIN_GAPS} gaps: {(per >= c3.MIN_GAPS).sum():,}")
        if (per >= c3.MIN_GAPS).sum() > 0:
            for name, gg, hh in [("raw", cg, h_raw), ("normalised v2", self_normalise_v2(cg, ref), h_n)]:
                s = c3.sessions(c3.score(gg, models, one_second=(name == "raw")), pi0, h=hh)
                log(f"   {name}: called human-steered {s['alarm'].mean():.1%} of {len(s):,} actors; "
                    f"pi_hat {q(s['pi_hat'], (0.5, 0.9))}")
                RES[f"collusion_{name}"] = dict(n=len(s), alarm=float(s["alarm"].mean()))
            log("   caution: wiki edits are not tool calls, and one actor id may cover several agents")

    section("Conformal check: swap the calibration and evaluation halves")
    s_n = s_n.copy()
    s_n["half"] = s_n["repo_id"].map(lambda r: c3.bucket(r, 2))
    w = lambda d: np.maximum((d["ci_hi"] - d["ci_lo"]) / 2, 0.01)
    for cal_h, ev_h in [(0, 1), (1, 0)]:
        cal, ev = s_n[s_n["half"] == cal_h], s_n[s_n["half"] == ev_h]
        sc = np.sort(np.abs(cal["pi_hat"] - cal["true_share"]) / w(cal))
        k = min(int(np.ceil((len(sc) + 1) * 0.95)), len(sc))
        qh = sc[k - 1]
        lo, hi = np.clip(ev["pi_hat"] - qh * w(ev), 0, 1), np.clip(ev["pi_hat"] + qh * w(ev), 0, 1)
        cov = ((lo <= ev["true_share"]) & (ev["true_share"] <= hi)).mean()
        log(f"   calibrate on half {cal_h} ({len(cal):,}) -> evaluate on half {ev_h} ({len(ev):,}): "
            f"q = {qh:.2f}, coverage {cov:.1%}")
        RES[f"conformal_{cal_h}_{ev_h}"] = float(cov)

    json.dump({"pi0": pi0, "h_raw": h_raw, "h_norm": h_n, "ref_median": ref, "min_think_s": MIN_THINK_S,
               "warmup": c3.WARMUP}, open(c3.MODELS / "cusum_v3.json", "w"))
    json.dump(RES, open("selfnorm_results.json", "w"), indent=1, default=str)
    log("\nDone. Send selfnorm_summary.txt back.")
    c3._out.close()


if __name__ == "__main__":
    main()
