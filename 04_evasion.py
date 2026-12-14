"""Step 4 - evasion (G) against the final timing detector (own-rhythm normalisation v2 + CUSUM).

G1  An AUTONOMOUS agent fakes human oversight (wants to be called human-steered).
    Base: autonomous TEST sessions. Attacks on its gaps:
      K1  naive jitter: add a random delay (exponential, mean d) to EVERY gap
      K2  informed mimicry: with probability p per gap, insert a pause sampled from f_H (the human gap model)
    Measured: success (alarm raised and not flagged as anomalous), pi_hat reached, slowdown rho.
    Cost bound (mixture means):   rho = 1 + p * (mu_H / mu_A - 1)

G2  A HUMAN-STEERED session hides the human (AI-washing; wants NOT to be called steered).
    Base: steered TEST sessions. Attacks:
      queued prompts: a share q of the human gaps is replaced by ordinary agent gaps (human queues work ahead)
      fast human:     every human gap is shortened by a factor c (human answers faster)

Needs 03c_improve.py in the same folder; uses models/timing_models.joblib and models/cusum_v3.json.
Run:     uv run python 04_evasion.py
Outputs: evasion_summary.txt (send back), figures/g_*.png, evasion_results.json
"""
import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("c3", Path(__file__).with_name("03c_improve.py"))
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)
c3._out = open("evasion_summary.txt", "w")
log, section, q, wilson = c3.log, c3.section, c3.q, c3.wilson
RNG = np.random.default_rng(11)
RES = {}
MIN_THINK_S = 1.0
AGENT_MODE_S = 15.0           # "agent-like" gaps are shorter than this
N_STEERED = 1500              # steered test sessions used for G2 (random sample)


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

    def run(self, g):
        """g: session_id, j, gap_s, lab, lab2, agent (+ split, repo_id). Returns one row per session."""
        g = g.copy()
        g["x"] = np.log(np.maximum(g["gap_s"].to_numpy(dtype=float), c3.GAP_FLOOR))
        gn = self_normalise_v2(g, self.ref)
        gn = c3.score(gn, self.models, keys=c3.harness_keys(gn, self.models))
        s = c3.sessions(gn, self.pi0, h=self.h)
        mass = gn[gn["lab"] != "D"].groupby("session_id")["gap_s"].apply(lambda v: (v < AGENT_MODE_S).mean())
        s["agent_mass"] = s["session_id"].map(mass)
        s["mean_gap"] = s["session_id"].map(gn[gn["lab"] != "D"].groupby("session_id")["gap_s"].mean())
        if self.mass_thr is not None:
            s["anomalous"] = s["agent_mass"] < self.mass_thr
        return s


def attack_jitter(g, mean_delay):
    g = g.copy()
    g["gap_s"] = g["gap_s"] + RNG.exponential(mean_delay, len(g))
    return g


def attack_mimic(g, p, fH):
    g = g.copy()
    hit = RNG.random(len(g)) < p
    pauses = np.exp(fH.sample(int(hit.sum()))[0].ravel()) if hit.any() else np.array([])
    gap = g["gap_s"].to_numpy(dtype=float).copy()
    gap[hit] = gap[hit] + pauses
    g["gap_s"] = gap
    return g


def attack_queue(g, share, fA):
    g = g.copy()
    hmask = (g["lab"] == "H").to_numpy()
    pick = hmask & (RNG.random(len(g)) < share)
    gap = g["gap_s"].to_numpy(dtype=float).copy()
    if pick.any():
        gap[pick] = np.exp(fA.sample(int(pick.sum()))[0].ravel())
    g["gap_s"] = gap
    return g


def attack_fast_human(g, factor):
    g = g.copy()
    hmask = (g["lab"] == "H").to_numpy()
    gap = g["gap_s"].to_numpy(dtype=float).copy()
    gap[hmask] = gap[hmask] * factor
    g["gap_s"] = gap
    return g


def main():
    models = joblib.load(c3.MODELS / "timing_models.joblib")
    cfg = json.load(open(c3.MODELS / "cusum_v3.json"))
    det = Detector(models, cfg)
    g = c3.relabel(pd.read_parquet(c3.DATA / "gaps_swechat.parquet"))
    g["agent"] = g["agent"].astype("object").fillna("unknown")
    keep = ["session_id", "j", "t", "gap_s", "lab", "lab2", "agent", "split", "repo_id"]
    g = g[keep]
    tr, te = g[g["split"] == "train"], g[g["split"] == "test"]

    # anomaly guard: real sessions (train) almost always keep a block of short agent gaps
    s_tr = det.run(tr)
    det.mass_thr = float(np.quantile(s_tr["agent_mass"].dropna(), 0.01))
    mu_A = float(tr.loc[tr["lab"] == "A", "gap_s"].mean())
    mu_H = float(tr.loc[tr["lab"] == "H", "gap_s"].mean())
    med_A = float(tr.loc[tr["lab"] == "A", "gap_s"].median())
    med_H = float(tr.loc[tr["lab"] == "H", "gap_s"].median())
    log(f"detector: own-rhythm normalised CUSUM, pi0={det.pi0:.3f}, h={det.h:.2f}")
    log(f"anomaly guard: a session is 'too steered to be real' if under {det.mass_thr:.1%} of its gaps are < {AGENT_MODE_S:.0f} s "
        f"(1st percentile of real training sessions)")
    log(f"training means: mu_A = {mu_A:.1f} s, mu_H = {mu_H:.1f} s (medians {med_A:.1f} s / {med_H:.1f} s); "
        f"ratio mu_H/mu_A = {mu_H / mu_A:.0f}")
    RES.update(mu_A=mu_A, mu_H=mu_H, mass_thr=det.mass_thr)

    s_te = det.run(te)
    auto_ids = s_te.query("true_share == 0")["session_id"]
    base_auto = te[te["session_id"].isin(auto_ids)]
    steer_ids = s_te.query("true_share > 0")["session_id"]
    steer_ids = RNG.choice(steer_ids.to_numpy(), min(N_STEERED, len(steer_ids)), replace=False)
    base_steer = te[te["session_id"].isin(steer_ids)]
    log(f"test sessions: autonomous {len(auto_ids):,} (G1 base), steered sample {len(steer_ids):,} (G2 base)")

    # ------------------------------------------------------------------ G1
    section("G1  Autonomous agent fakes human oversight (attacker WANTS an alarm)")
    s0 = det.run(base_auto)
    mean0 = s0["mean_gap"].mean()
    rows = []

    def g1_row(kind, level, s):
        rho = s["mean_gap"].mean() / mean0
        alarm = s["alarm"].mean()
        anom = s["anomalous"].mean()
        success = (s["alarm"] & ~s["anomalous"]).mean()
        r = dict(attack=kind, level=level, rho=rho, alarm=alarm, flagged_anomalous=anom, success=success,
                 pi_hat_med=float(s["pi_hat"].median()))
        rows.append(r)
        log(f"   {kind:22s} {level:>8}: slowdown rho={rho:5.2f}  called steered {alarm:6.1%}  "
            f"flagged too-steered {anom:6.1%}  -> attack succeeds {success:6.1%}  (median pi_hat {r['pi_hat_med']:.3f})")

    g1_row("none (K0)", "-", s0)
    for d in [5, 15, 30, 60, 120, 300]:
        g1_row("K1 jitter every gap", f"{d}s", det.run(attack_jitter(base_auto, d)))
    for p in [0.01, 0.02, 0.05, 0.10, 0.20]:
        s = det.run(attack_mimic(base_auto, p, models["fH"]))
        g1_row("K2 sparse f_H pauses", f"p={p:.2f}", s)
        rows[-1]["rho_bound"] = 1 + p * (mu_H / mu_A - 1)
    for r in rows:
        if "rho_bound" in r:
            log(f"   K2 p={float(r['level'][2:]):.2f}: measured slowdown {r['rho']:.1f}x vs mixture formula "
                f"1 + p(mu_H/mu_A - 1) = {r['rho_bound']:.1f}x")
    RES["G1"] = rows

    # ------------------------------------------------------------------ G2
    section("G2  Human-steered session hides the human (attacker wants NO alarm)")
    s1 = det.run(base_steer)
    rows2 = []

    def g2_row(kind, level, s):
        det_rate = (s["alarm"] & ~s["premature"]).mean() if "premature" in s else s["alarm"].mean()
        r = dict(attack=kind, level=level, detected=float(det_rate), pi_hat_med=float(s["pi_hat"].median()))
        rows2.append(r)
        log(f"   {kind:26s} {level:>9}: still detected {det_rate:6.1%}  (median pi_hat {r['pi_hat_med']:.3f})")

    g2_row("none", "-", s1)
    for share in [0.25, 0.5, 0.75, 1.0]:
        g2_row("queued prompts (hidden)", f"{share:.0%}", det.run(attack_queue(base_steer, share, models["fA"]["pooled"])))
    for c in [0.5, 0.2, 0.1, 0.05]:
        sc = attack_fast_human(base_steer, c)
        h_med = sc.loc[sc["lab"] == "H", "gap_s"].median()
        g2_row("fast human (x factor)", f"x{c} ({h_med:.0f}s)", det.run(sc))
    RES["G2"] = rows2

    # ------------------------------------------------------------------ figure
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for kind, mk in [("K1 jitter every gap", "o-"), ("K2 sparse f_H pauses", "s-")]:
        sub = d[d["attack"] == kind]
        ax[0].plot(sub["rho"], sub["success"], mk, label=kind)
    ax[0].axhline(d.loc[d["attack"] == "none (K0)", "success"].iloc[0], color="grey", ls=":", label="no attack")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("slowdown of the agent (rho, log scale)")
    ax[0].set_ylabel("attack succeeds (called steered, not flagged)")
    ax[0].set_ylim(0, 1)
    ax[0].legend(fontsize=8)
    ax[0].set_title("G1: agent faking human oversight")
    d2 = pd.DataFrame(rows2)
    for kind, mk in [("queued prompts (hidden)", "o-"), ("fast human (x factor)", "s-")]:
        sub = d2[d2["attack"] == kind]
        ax[1].plot(range(len(sub)), sub["detected"], mk, label=kind)
        for i, lv in enumerate(sub["level"]):
            ax[1].annotate(lv.split(" ")[0], (i, sub["detected"].iloc[i]), fontsize=7, textcoords="offset points", xytext=(0, 5))
    ax[1].axhline(d2["detected"].iloc[0], color="grey", ls=":", label="no attack")
    ax[1].set_ylim(0, 1)
    ax[1].set_xticks([])
    ax[1].set_xlabel("attack strength (increasing)")
    ax[1].set_ylabel("steered sessions still detected")
    ax[1].legend(fontsize=8)
    ax[1].set_title("G2: human hiding behind the agent")
    fig.tight_layout()
    fig.savefig(c3.FIG / "g_evasion.png", dpi=150)
    plt.close(fig)

    json.dump(RES, open("evasion_results.json", "w"), indent=1, default=float)
    log("\nSaved: evasion_results.json, figures/g_evasion.png")
    log("Done. Send evasion_summary.txt and figures/g_evasion.png back.")
    c3._out.close()


if __name__ == "__main__":
    main()
