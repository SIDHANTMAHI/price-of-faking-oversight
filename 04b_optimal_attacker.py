"""Step 4b - the optimal timing attacker (K3) and a pause-shape defence.

K3 knows f_A, f_H, pi0 and h (white box). Each inserted pause of length tau adds CUSUM evidence
    m(tau) = log[(1 - pi0) + pi0 * f_H(tau) / f_A(tau)]
at a cost of tau seconds. The cheapest convincing pause maximises evidence per second:
    tau* = argmax_tau  m(tau) / tau
Cost of faking a human share p with pauses of length tau*:   rho ~ 1 + p * tau* / mean_gap
(much lower than with pauses drawn from f_H, whose mean is inflated by multi-hour breaks).

Attacks (on autonomous TEST sessions):
  K3 alarm-once     k consecutive pauses of tau*, k = ceil(h / m(tau*)), at a random point
  K3 sustained      a tau* pause after each gap with probability p
  K3 + jitter       as above, pause length lognormal around tau* (to dodge the shape check)
Defence: shape check. Real human pauses vary a lot in length; a session whose human-like gaps
(llr > 0, at least 3) have a log-length spread below the 1st percentile of real steered sessions is flagged.

Needs 03c_improve.py; reads evasion_results.json from step 4 for the combined figure.
Run:     uv run python 04b_optimal_attacker.py
Outputs: evasion_k3_summary.txt (send back), figures/g_evasion_v2.png, evasion_k3_results.json
"""
import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("c3", Path(__file__).with_name("03c_improve.py"))
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)
c3._out = open("evasion_k3_summary.txt", "w")
log, section, q = c3.log, c3.section, c3.q
RNG = np.random.default_rng(23)
RES = {}
MIN_THINK_S = 1.0
AGENT_MODE_S = 15.0


def self_normalise_v2(g, ref_median, warmup=c3.WARMUP):
    g = g.sort_values(["session_id", "j"]).copy()
    y = g["x"].where(g["gap_s"].astype(float) >= MIN_THINK_S)
    grp = y.groupby(g["session_id"])
    run = grp.transform(lambda s: s.expanding().median().shift(1))
    cnt = grp.transform(lambda s: s.notna().cumsum().shift(1)).fillna(0)
    shift = np.where(cnt >= warmup, np.maximum(0.0, run - ref_median), 0.0)
    g["x"] = g["x"] - np.nan_to_num(shift)
    return g


class Detector:
    def __init__(self, models, cfg):
        self.models, self.pi0, self.h, self.ref = models, cfg["pi0"], cfg["h_norm"], cfg["ref_median"]
        self.mass_thr = None
        self.shape_thr = None

    def scored(self, g):
        g = g.copy()
        g["x"] = np.log(np.maximum(g["gap_s"].to_numpy(dtype=float), c3.GAP_FLOOR))
        gn = self_normalise_v2(g, self.ref)
        return c3.score(gn, self.models, keys=c3.harness_keys(gn, self.models))

    def run(self, g):
        gn = self.scored(g)
        s = c3.sessions(gn, self.pi0, h=self.h)
        nd = gn[gn["lab"] != "D"]
        s["agent_mass"] = s["session_id"].map(nd.groupby("session_id")["gap_s"].apply(lambda v: (v < AGENT_MODE_S).mean()))
        s["mean_gap"] = s["session_id"].map(nd.groupby("session_id")["gap_s"].mean())
        hl = nd[nd["llr"] > 0].groupby("session_id")["x"]
        s["n_humanlike"] = s["session_id"].map(hl.size()).fillna(0)
        s["humanlike_sd"] = s["session_id"].map(hl.std())
        if self.mass_thr is not None:
            s["anomalous"] = s["agent_mass"] < self.mass_thr
        if self.shape_thr is not None:
            s["too_regular"] = (s["n_humanlike"] >= 3) & (s["humanlike_sd"] < self.shape_thr)
        return s


def evidence_curve(models, key, pi0, grid):
    llr = c3.logpdf(models["fH"], np.log(grid)) - c3.logpdf(models["fA"][key], np.log(grid))
    return np.logaddexp(np.log1p(-pi0), np.log(pi0) + llr)


def add_pauses(g, taus_for_session):
    """taus_for_session: function(session_df) -> array of added seconds per gap (same length)."""
    out = []
    for sid, sub in g.groupby("session_id", sort=False):
        sub = sub.sort_values("j").copy()
        sub["gap_s"] = sub["gap_s"].to_numpy(dtype=float) + taus_for_session(sub)
        out.append(sub)
    return pd.concat(out)


def main():
    models = joblib.load(c3.MODELS / "timing_models.joblib")
    cfg = json.load(open(c3.MODELS / "cusum_v3.json"))
    det = Detector(models, cfg)
    g = c3.relabel(pd.read_parquet(c3.DATA / "gaps_swechat.parquet"))
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    g = g[["session_id", "j", "t", "gap_s", "lab", "lab2", "agent", "split", "repo_id"]]
    tr, te = g[g["split"] == "train"], g[g["split"] == "test"]

    s_tr = det.run(tr)
    det.mass_thr = float(np.quantile(s_tr["agent_mass"].dropna(), 0.01))
    st_steer = s_tr[(s_tr["true_share"] > 0) & (s_tr["n_humanlike"] >= 3)]
    det.shape_thr = float(np.quantile(st_steer["humanlike_sd"].dropna(), 0.01))
    log(f"detector: pi0={det.pi0:.3f}, h={det.h:.2f}")
    log(f"shape check: flag if >= 3 human-like gaps and their log-length spread (sd) < {det.shape_thr:.3f} "
        f"(1st percentile of {len(st_steer):,} real steered training sessions)")

    section("The cheapest convincing pause tau* (evidence per second of delay)")
    grid = np.exp(np.linspace(np.log(5), np.log(4 * 3600), 600))
    keys = sorted(set(models["harness_map"].values()))
    tau_star, m_star = {}, {}
    for key in keys:
        m = evidence_curve(models, key, det.pi0, grid)
        i = int(np.argmax(m / grid))
        tau_star[key], m_star[key] = float(grid[i]), float(m[i])
        k = int(np.ceil(det.h / m[i])) if m[i] > 0 else -1
        log(f"   f_A[{key:12s}]: tau* = {grid[i]:6.0f} s, evidence per pause m(tau*) = {m[i]:.2f}, "
            f"pauses needed for one alarm k = {k}  -> about {k * grid[i] / 60:.0f} min of added delay")
    RES["tau_star"], RES["m_star"] = tau_star, m_star

    s_te = det.run(te)
    auto_ids = s_te.query("true_share == 0")["session_id"]
    base = te[te["session_id"].isin(auto_ids)]
    steer = s_te[s_te["true_share"] > 0]
    fa_shape = steer["too_regular"].mean()
    log(f"\nshape check on REAL steered test sessions (false 'too regular' flags): {fa_shape:.1%} of {len(steer):,}")
    RES["shape_fa_real_steered"] = float(fa_shape)
    s0 = det.run(base)
    mean0 = s0["mean_gap"].mean()
    keymap = base.groupby("session_id")["agent"].first().map(lambda h: models["harness_map"].get(h, "pooled"))

    rows = []

    def record(kind, level, s, extra=None):
        rho = s["mean_gap"].mean() / mean0
        alarm = s["alarm"].mean()
        caught = (s["anomalous"] | s["too_regular"])
        succ = (s["alarm"] & ~caught).mean()
        r = dict(attack=kind, level=level, rho=float(rho), alarm=float(alarm), caught_mass=float(s["anomalous"].mean()),
                 caught_shape=float(s["too_regular"].mean()), success=float(succ), pi_hat_med=float(s["pi_hat"].median()))
        if extra:
            r.update(extra)
        rows.append(r)
        log(f"   {kind:24s} {level:>10}: slowdown {rho:5.2f}x  called steered {alarm:6.1%}  caught (mass {r['caught_mass']:5.1%}, "
            f"shape {r['caught_shape']:5.1%})  -> succeeds {succ:6.1%}  median pi_hat {r['pi_hat_med']:.3f}")

    section("K3 attacks on autonomous TEST sessions (attacker wants an alarm)")
    record("none", "-", s0)

    def once(sub, jitter=0.0):
        key = keymap[sub["session_id"].iloc[0]]
        k = int(np.ceil(det.h / m_star[key]))
        add = np.zeros(len(sub))
        start = RNG.integers(min(c3.WARMUP + 2, max(0, len(sub) - k)), max(c3.WARMUP + 3, len(sub) - k + 1))
        idx = np.arange(start, min(start + k, len(sub)))
        add[idx] = tau_star[key] * (np.exp(RNG.normal(0, jitter, len(idx))) if jitter else 1.0)
        return add

    record("K3 alarm-once", "exact", det.run(add_pauses(base, lambda s: once(s))))
    record("K3 alarm-once", "jitter.5", det.run(add_pauses(base, lambda s: once(s, 0.5))))
    for p in [0.01, 0.02, 0.05, 0.10, 0.20]:
        for jit in [0.0, 0.5]:
            def sustained(sub, p=p, jit=jit):
                key = keymap[sub["session_id"].iloc[0]]
                hit = RNG.random(len(sub)) < p
                return np.where(hit, tau_star[key] * (np.exp(RNG.normal(0, jit, len(sub))) if jit else 1.0), 0.0)
            s = det.run(add_pauses(base, sustained))
            formula = 1 + p * np.mean([tau_star[keymap[sid]] for sid in base["session_id"].unique()]) / mean0
            record("K3 sustained" + (" + jitter" if jit else ""), f"p={p:.2f}", s, dict(rho_formula=float(formula)))
    for r in rows:
        if "rho_formula" in r:
            log(f"   {r['attack']:24s} {r['level']}: measured slowdown {r['rho']:.2f}x vs formula 1 + p*tau*/mean_gap = {r['rho_formula']:.2f}x")
    RES["K3"] = rows

    # ------------------------------------------------------------------ combined figure
    try:
        prev = json.load(open("evasion_results.json"))
    except FileNotFoundError:
        prev = {}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    fmt = FuncFormatter(lambda v, _: f"{v:g}x")
    d1 = pd.DataFrame(prev.get("G1", []))
    series = []
    if len(d1):
        series += [(d1[d1["attack"].str.startswith("K1")], "K1 naive jitter", "o-"),
                   (d1[d1["attack"].str.startswith("K2")], "K2 pauses drawn from f_H", "s-")]
    d3 = pd.DataFrame(rows)
    series += [(d3[d3["attack"] == "K3 sustained"], "K3 optimal pauses (tau*)", "^-"),
               (d3[d3["attack"] == "K3 sustained + jitter"], "K3 optimal + jitter", "v--")]
    for sub, lab, mk in series:
        if len(sub):
            ax[0].plot(sub["rho"], sub["success"], mk, label=lab)
    base_succ = d3.loc[d3["attack"] == "none", "success"].iloc[0]
    ax[0].axhline(base_succ, color="grey", ls=":", label="no attack (false alarm)")
    ax[0].set_xscale("log")
    ax[0].xaxis.set_major_formatter(fmt)
    ax[0].xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax[0].set_xlabel("slowdown of the agent")
    ax[0].set_ylabel("attack succeeds (called steered, not caught)")
    ax[0].set_ylim(0, 1)
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("G1: autonomous agent faking human oversight", fontsize=10)
    d2 = pd.DataFrame(prev.get("G2", []))
    if len(d2):
        base2 = d2["detected"].iloc[0]
        qd = d2[d2["attack"].str.startswith("queued")]
        ax[1].plot([0] + [float(v.strip("%")) for v in qd["level"]], [base2] + list(qd["detected"]), "o-")
        ax[1].set_xlabel("human prompts queued in advance (%)")
        ax[1].set_ylabel("steered sessions still detected")
        ax[1].set_ylim(0, 1)
        ax[1].set_title("G2a: human queues instructions", fontsize=10)
        fd = d2[d2["attack"].str.startswith("fast")]
        secs = [float(v.split("(")[1].rstrip("s)")) for v in fd["level"]]
        orig = secs[0] / 0.5 if len(secs) else np.nan
        ax[2].plot([orig] + secs, [base2] + list(fd["detected"]), "s-", color="C1")
        ax[2].set_xscale("log")
        ax[2].invert_xaxis()
        ax[2].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax[2].xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax[2].set_xticks([round(orig)] + [round(v) for v in secs])
        ax[2].set_xlabel("median human reply time (s, faster to the right)")
        ax[2].set_ylim(0, 1)
        ax[2].set_title("G2b: human replies faster", fontsize=10)
    fig.tight_layout()
    fig.savefig(c3.FIG / "g_evasion_v2.png", dpi=150)
    plt.close(fig)

    json.dump(RES, open("evasion_k3_results.json", "w"), indent=1, default=float)
    log("\nSaved: evasion_k3_results.json, figures/g_evasion_v2.png")
    log("Done. Send evasion_k3_summary.txt and figures/g_evasion_v2.png back.")
    c3._out.close()


if __name__ == "__main__":
    main()
