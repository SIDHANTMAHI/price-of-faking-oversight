"""Step 1 - inspect the three datasets before building anything.

Downloads only small pieces (one shard per table), prints schemas, timestamp
coverage, action types and a first look at gap distributions.

Run:  uv run python 01_inspect.py
Output: inspect_report.txt (send this file back)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

MAX_BYTES = 1_500_000_000          # never pull a single file bigger than 1.5 GB
DATA_DIR = Path("data_raw")
REPORT = Path("inspect_report.txt")

DATASETS = {
    "swechat": "SALT-NLP/SWE-chat",
    "tracecommons": "trace-commons/agent-traces",
    "agentlogs": "risenlab/agentlogs",
}

api = HfApi()
_out = open(REPORT, "w")


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    _out.write(msg + "\n")
    _out.flush()


def section(title):
    log("\n" + "=" * 78)
    log(title)
    log("=" * 78)


def list_files(repo):
    """All files in a dataset repo with sizes (bytes)."""
    files = []
    for item in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
        size = getattr(item, "size", None)
        if size is not None:                       # skip folders
            files.append((item.path, size))
    return files


def smallest(files, must_contain, suffixes=(".parquet",)):
    """Smallest file whose path contains `must_contain` and ends with a suffix."""
    cands = [(p, s) for p, s in files
             if must_contain in p and p.endswith(suffixes) and s <= MAX_BYTES]
    return min(cands, key=lambda x: x[1]) if cands else None


def fetch(repo, path):
    return hf_hub_download(repo, path, repo_type="dataset", local_dir=DATA_DIR / repo.replace("/", "__"))


def short(v, n=160):
    s = str(v)
    return s if len(s) <= n else s[:n] + "..."


def quantiles(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "no data"
    qs = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return (f"n={len(x)}  p5={qs[0]:.2f}s  p25={qs[1]:.2f}s  median={qs[2]:.2f}s  "
            f"p75={qs[3]:.2f}s  p95={qs[4]:.2f}s")


def describe_parquet(local_path, sample_rows=200_000):
    pf = pq.ParquetFile(local_path)
    log(f"rows in this shard: {pf.metadata.num_rows:,}")
    log("schema:")
    for field in pf.schema_arrow:
        log(f"   {field.name}: {field.type}")
    batch = next(pf.iter_batches(batch_size=sample_rows))
    return batch.to_pandas()


def to_utc(series):
    return pd.to_datetime(series, utc=True, errors="coerce", format="mixed")


# --------------------------------------------------------------------------
# 1. SWE-chat
# --------------------------------------------------------------------------
def inspect_swechat():
    repo = DATASETS["swechat"]
    section(f"SWE-chat  ({repo})")
    files = list_files(repo)
    log(f"{len(files)} files, {sum(s for _, s in files) / 1e9:.2f} GB total")
    for p, s in sorted(files)[:60]:
        log(f"   {s / 1e6:9.1f} MB  {p}")

    main_conv = [f for f in files if "subagent" not in f[0]]       # skip conversations_subagents
    pick = smallest(main_conv, "conversations") or smallest(files, "conversations")
    if pick is None:
        log("!! no conversations parquet found - check the file list above")
        return
    log(f"\nconversations shard used: {pick[0]} ({pick[1] / 1e6:.1f} MB)")
    df = describe_parquet(fetch(repo, pick[0]))

    for col in ["role", "turn_type", "tool_name", "category", "bash_category"]:
        if col in df.columns:
            log(f"\ncounts of {col} (top 15):")
            for k, v in df[col].value_counts(dropna=False).head(15).items():
                log(f"   {short(k, 40):40s} {v:,}")

    if "timestamp" not in df.columns:
        log("!! no 'timestamp' column")
        return
    df["ts"] = to_utc(df["timestamp"])
    log(f"\ntimestamp raw dtype: {df['timestamp'].dtype}; example: {short(df['timestamp'].iloc[0])}")
    log(f"rows with a parseable timestamp: {df['ts'].notna().mean():.1%}")

    order_col = "turn_number" if "turn_number" in df.columns else "ts"
    df = df.sort_values(["session_id", order_col])
    df["gap_s"] = df.groupby("session_id")["ts"].diff().dt.total_seconds()
    neg = (df["gap_s"] < 0).mean()
    log(f"share of negative gaps when ordered by {order_col}: {neg:.2%} (should be ~0)")
    log(f"share of exactly-zero gaps: {(df['gap_s'] == 0).mean():.2%}")

    if "role" in df.columns and "turn_type" in df.columns:
        df["kind"] = df["role"].astype(str) + ":" + df["turn_type"].astype(str)
        df["prev_kind"] = df.groupby("session_id")["kind"].shift()
        log("\nfirst look at gaps by transition (prev -> next), top 12 transitions:")
        top = df.groupby(["prev_kind", "kind"]).size().sort_values(ascending=False).head(12)
        for (a, b), n in top.items():
            g = df.loc[(df["prev_kind"] == a) & (df["kind"] == b), "gap_s"]
            log(f"   {short(a, 28):28s} -> {short(b, 28):28s} {quantiles(g)}")

    sess_sizes = df.groupby("session_id").size()
    log(f"\nsessions in sample: {len(sess_sizes):,}; rows per session median {sess_sizes.median():.0f}, "
        f"p95 {sess_sizes.quantile(0.95):.0f}")

    sid = sess_sizes[sess_sizes.between(20, 80)].index[0] if (sess_sizes.between(20, 80)).any() else sess_sizes.index[0]
    cols = [c for c in ["turn_number", "ts", "gap_s", "role", "turn_type", "tool_name", "category", "bash_category"]
            if c in df.columns]
    log(f"\nsample session {sid} (first 40 rows):")
    log(df.loc[df["session_id"] == sid, cols].head(40).to_string(index=False))

    tok_cols = [c for c in df.columns if "token" in c.lower()]
    log(f"\ntoken columns (for A5): {tok_cols}")
    for c in tok_cols[:4]:
        log(f"   {c}: non-null {df[c].notna().mean():.1%}, median {pd.to_numeric(df[c], errors='coerce').median()}")

    spick = smallest(files, "sessions")
    if spick:
        log(f"\nsessions table shard: {spick[0]}")
        sdf = describe_parquet(fetch(repo, spick[0]), sample_rows=50_000)
        for c in ["agent_percentage", "human_added"]:
            if c in sdf.columns:
                log(f"   {c}: {sdf[c].describe().to_dict()}")
        repo_cols = [c for c in sdf.columns if "repo" in c.lower()]
        log(f"   repository-like columns (for the repo split): {repo_cols}")


# --------------------------------------------------------------------------
# 2. Trace Commons
# --------------------------------------------------------------------------
def inspect_tracecommons():
    repo = DATASETS["tracecommons"]
    section(f"Trace Commons  ({repo})")
    files = list_files(repo)
    log(f"{len(files)} files, {sum(s for _, s in files) / 1e6:.1f} MB total")
    for p, s in sorted(files)[:15]:
        log(f"   {s / 1e6:9.2f} MB  {p}")

    pick = smallest(files, "sessions", suffixes=(".jsonl", ".json"))
    if pick is None:
        pick = smallest(files, "", suffixes=(".parquet",))
    if pick is None:
        log("!! no session file found")
        return
    log(f"\nfile used: {pick[0]}")
    local = fetch(repo, pick[0])

    if local.endswith(".parquet"):
        df = describe_parquet(local, sample_rows=5)
        row = df.iloc[0].to_dict()
        events = row.get("trace")
        events = list(events) if events is not None else []
    else:
        text = Path(local).read_text()
        try:
            obj = json.loads(text)
            events = obj if isinstance(obj, list) else obj.get("trace", obj.get("messages", [obj]))
        except json.JSONDecodeError:
            events = [json.loads(line) for line in text.splitlines() if line.strip()]

    log(f"events in this session: {len(events)}")
    keys = {}
    for e in events:
        if isinstance(e, str):
            try:
                e = json.loads(e)
            except json.JSONDecodeError:
                continue
        if isinstance(e, dict):
            for k in e:
                keys[k] = keys.get(k, 0) + 1
    log(f"event keys and how many events have them: {keys}")
    ts = []
    for e in events[:2000]:
        if isinstance(e, str):
            try:
                e = json.loads(e)
            except json.JSONDecodeError:
                continue
        if isinstance(e, dict) and "timestamp" in e:
            ts.append(e["timestamp"])
    log(f"events with a timestamp: {len(ts)} of {len(events)}")
    if len(ts) > 1:
        t = to_utc(pd.Series(ts)).sort_values()
        log("gaps between consecutive events: " + quantiles(t.diff().dt.total_seconds().dropna()))
    for e in events[:5]:
        log(f"   example event: {short(e, 300)}")


# --------------------------------------------------------------------------
# 3. AgentLogs
# --------------------------------------------------------------------------
def inspect_agentlogs():
    repo = DATASETS["agentlogs"]
    section(f"AgentLogs  ({repo})")
    files = list_files(repo)
    log(f"{len(files)} files, {sum(s for _, s in files) / 1e9:.2f} GB total")
    dirs = sorted({p.split("/")[0] for p, _ in files})
    log(f"top-level folders: {dirs}")

    pick = smallest(files, "agent_session_logs")
    if pick is None:
        log("!! no agent_session_logs parquet found - check folder names above")
        return
    log(f"\nagent_session_logs shard used: {pick[0]} ({pick[1] / 1e6:.1f} MB)")
    df = describe_parquet(fetch(repo, pick[0]), sample_rows=50_000)
    for _, row in df.head(3).iterrows():
        log("   example row: " + short(row.to_dict(), 600))

    time_cols = [c for c in df.columns if any(k in c.lower() for k in ["time", "date", "_at", "ts"])]
    log(f"\ntime-like columns: {time_cols}")
    for c in time_cols:
        log(f"   {c}: parseable {to_utc(df[c]).notna().mean():.1%}, example {short(df[c].iloc[0])}")
    type_cols = [c for c in df.columns if any(k in c.lower() for k in ["type", "tool", "kind", "action", "step"])]
    for c in type_cols[:5]:
        log(f"\ncounts of {c} (top 10):")
        for k, v in df[c].astype(str).value_counts().head(10).items():
            log(f"   {short(k, 50):50s} {v:,}")


if __name__ == "__main__":
    log(f"python {sys.version.split()[0]}, pandas {pd.__version__}")
    for fn in [inspect_swechat, inspect_tracecommons, inspect_agentlogs]:
        try:
            fn()
        except Exception as exc:                      # keep going, report the failure
            log(f"\n!! {fn.__name__} failed: {type(exc).__name__}: {exc}")
    log("\nDone. Send inspect_report.txt back.")
    _out.close()
