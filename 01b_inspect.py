"""Step 1b - targeted follow-up to 01_inspect.py.

1. SWE-chat: read only the small columns of the 6.4 GB conversations.parquet
   straight from Hugging Face (no full download; the big 'content' column is skipped).
2. Trace Commons: check timestamps in the Claude Code sessions.
3. AgentLogs: pull the nested per-step fields (data.created, model-call duration, tokens).

Run:  uv run python 01b_inspect.py
Output: inspect_report_b.txt (send this file back)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

REPORT = Path("inspect_report_b.txt")
DATA_DIR = Path("data_raw")
SWECHAT = "SALT-NLP/SWE-chat"
TRACE = "trace-commons/agent-traces"
AGENTLOGS = "risenlab/agentlogs"
ROW_GROUPS_TO_READ = 3            # sample of the big table; raise later if needed

api = HfApi()
fs = HfFileSystem()
_out = open(REPORT, "w")


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    _out.write(msg + "\n")
    _out.flush()


def section(title):
    log("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def short(v, n=200):
    s = str(v)
    return s if len(s) <= n else s[:n] + "..."


def quantiles(x):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "no data"
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return f"n={len(x)} p5={q[0]:.2f} p25={q[1]:.2f} med={q[2]:.2f} p75={q[3]:.2f} p95={q[4]:.2f}"


def to_utc(s):
    return pd.to_datetime(s, utc=True, errors="coerce", format="mixed")


def open_remote(repo, path):
    """File handle on a Hugging Face file; parquet readers fetch only the byte ranges they need."""
    return fs.open(f"datasets/{repo}/{path}", "rb", block_size=8 * 1024 * 1024)


def gap_report(df, sid_col, order_col, ts_col, kind_cols):
    df = df.sort_values([sid_col, order_col]).copy()
    df["_ts"] = to_utc(df[ts_col])
    log(f"rows with parseable {ts_col}: {df['_ts'].notna().mean():.1%}  (example: {short(df[ts_col].iloc[0], 40)})")
    df["gap_s"] = df.groupby(sid_col)["_ts"].diff().dt.total_seconds()
    log(f"negative gaps when ordered by {order_col}: {(df['gap_s'] < 0).mean():.2%}; "
        f"exactly zero: {(df['gap_s'] == 0).mean():.2%}")
    log("all gaps (s): " + quantiles(df["gap_s"]))
    if kind_cols:
        df["kind"] = df[kind_cols].astype(str).agg(":".join, axis=1)
        df["prev_kind"] = df.groupby(sid_col)["kind"].shift()
        log("gaps by transition (prev -> next), top 15:")
        top = df.groupby(["prev_kind", "kind"]).size().sort_values(ascending=False).head(15)
        for (a, b), _ in top.items():
            g = df.loc[(df["prev_kind"] == a) & (df["kind"] == b), "gap_s"]
            log(f"   {short(a, 34):34s} -> {short(b, 34):34s} {quantiles(g)}")
    return df


# --------------------------------------------------------------------------
def swechat():
    section("SWE-chat: conversations.parquet (selected columns, read remotely)")
    pf = pq.ParquetFile(open_remote(SWECHAT, "conversations.parquet"))
    log(f"total rows: {pf.metadata.num_rows:,}; row groups: {pf.num_row_groups}")
    names = [f.name for f in pf.schema_arrow]
    log("schema:")
    for f in pf.schema_arrow:
        log(f"   {f.name}: {f.type}")

    ts_col = next((c for c in ["timestamp", "ts", "created_at"] if c in names), None)
    wanted = [c for c in ["session_id", "repo_id", "turn_number", "role", "turn_type", "tool_name",
                          "category", "bash_category", "orchestration_kind", "model",
                          "input_tokens", "output_tokens", ts_col] if c and c in names]
    log(f"\nreading columns {wanted} from {ROW_GROUPS_TO_READ} row groups")
    tables = [pf.read_row_group(i, columns=wanted) for i in range(min(ROW_GROUPS_TO_READ, pf.num_row_groups))]
    df = pa.concat_tables(tables).to_pandas()
    log(f"sample rows: {len(df):,}; sessions: {df['session_id'].nunique():,}")

    for col in ["role", "turn_type", "tool_name", "category", "bash_category", "model"]:
        if col in df.columns:
            log(f"\ncounts of {col} (top 15):")
            for k, v in df[col].value_counts(dropna=False).head(15).items():
                log(f"   {short(k, 45):45s} {v:,}")

    if ts_col is None:
        log("!! no timestamp-like column")
        return
    log("")
    kind_cols = [c for c in ["role", "turn_type"] if c in df.columns]
    df = gap_report(df, "session_id", "turn_number" if "turn_number" in df.columns else "_ts", ts_col, kind_cols)

    if "output_tokens" in df.columns:
        sub = df[(df["output_tokens"] > 0) & df["gap_s"].notna()]
        if len(sub) > 50:
            r = np.corrcoef(np.log1p(sub["output_tokens"]), np.log1p(sub["gap_s"].clip(lower=0)))[0, 1]
            log(f"\nA5 first look: corr(log tokens, log gap) on rows with tokens > 0: {r:.3f} (n={len(sub)})")

    sizes = df.groupby("session_id").size()
    sid = sizes[sizes.between(25, 120)].index[0] if sizes.between(25, 120).any() else sizes.index[0]
    cols = [c for c in ["turn_number", "_ts", "gap_s", "role", "turn_type", "tool_name", "bash_category",
                        "output_tokens"] if c in df.columns]
    log(f"\nsample session {sid} (first 40 rows):")
    log(df.loc[df["session_id"] == sid, cols].head(40).to_string(index=False))

    section("SWE-chat: sessions.parquet and repositories.parquet")
    for name in ["sessions.parquet", "repositories.parquet"]:
        local = hf_hub_download(SWECHAT, name, repo_type="dataset", local_dir=DATA_DIR / "swechat")
        t = pq.read_table(local)
        log(f"\n{name}: {t.num_rows:,} rows")
        for f in t.schema:
            log(f"   {f.name}: {f.type}")
        sdf = t.to_pandas()
        for c in ["agent_percentage", "human_added", "session_started_at", "session_ended_at"]:
            if c in sdf.columns:
                log(f"   {c}: {short(sdf[c].describe().to_dict(), 300)}")


# --------------------------------------------------------------------------
def tracecommons():
    section("Trace Commons: Claude Code sessions")
    files = [(i.path, i.size) for i in api.list_repo_tree(TRACE, repo_type="dataset", recursive=True)
             if getattr(i, "size", None) and i.path.startswith("sessions/") and i.path.endswith(".jsonl")]
    by_harness = {}
    for p, _ in files:
        by_harness.setdefault(p.split("/")[1], []).append(p)
    log("sessions per harness: " + str({k: len(v) for k, v in by_harness.items()}))

    for path in sorted(by_harness.get("claude_code", []))[:3]:
        local = hf_hub_download(TRACE, path, repo_type="dataset", local_dir=DATA_DIR / "tracecommons")
        events = [json.loads(line) for line in Path(local).read_text().splitlines() if line.strip()]
        ts = [e.get("timestamp") for e in events if isinstance(e, dict)]
        types = pd.Series([e.get("type") for e in events if isinstance(e, dict)]).value_counts().head(8).to_dict()
        log(f"\n{path}: {len(events)} events, with timestamp: {sum(t is not None for t in ts)}")
        log(f"   event types: {types}")
        t = to_utc(pd.Series([x for x in ts if x])).sort_values()
        log("   gaps (s): " + quantiles(t.diff().dt.total_seconds().dropna()))
        log(f"   top-level keys of first event: {list(events[0].keys()) if events else []}")


# --------------------------------------------------------------------------
def field(arr, *path):
    """Walk nested struct fields; returns None if a field is missing."""
    for p in path:
        if not pa.types.is_struct(arr.type) or arr.type.get_field_index(p) < 0:
            return None
        arr = pc.struct_field(arr, p)
    return arr


def agentlogs():
    section("AgentLogs: agent_session_logs nested per-step fields")
    files = sorted((i.path, i.size) for i in api.list_repo_tree(AGENTLOGS, repo_type="dataset", recursive=True)
                   if getattr(i, "size", None) and i.path.startswith("agent_session_logs/")
                   and i.path.endswith(".parquet"))
    log(f"agent_session_logs files: {len(files)}")
    path = min(files, key=lambda x: x[1])[0]
    local = hf_hub_download(AGENTLOGS, path, repo_type="dataset", local_dir=DATA_DIR / "agentlogs")
    t = pq.read_table(local, columns=["session", "entry_index", "data"])
    data = t.column("data").combine_chunks()
    df = pd.DataFrame({
        "session_id": field(t.column("session").combine_chunks(), "id").to_pandas(),
        "entry_index": t.column("entry_index").to_pandas(),
    })
    for name, p in {"created": ("created",), "kind": ("kind",), "role": ("role",), "model": ("model",),
                    "performedBy": ("performedBy",), "turn": ("turn",),
                    "modelCallDurationMs": ("modelCallDurationMs",),
                    "time_in_ms": ("usage", "time_in_ms"),
                    "completion_tokens": ("usage", "completion_tokens"),
                    "tool_event": ("toolTelemetry", "event")}.items():
        a = field(data, *p)
        df[name] = a.to_pandas() if a is not None else np.nan
    log(f"rows: {len(df):,}; sessions: {df['session_id'].nunique():,}")
    for c in df.columns[2:]:
        log(f"   {c}: non-null {df[c].notna().mean():.1%}, example {short(df[c].dropna().iloc[0] if df[c].notna().any() else None, 60)}")
    for c in ["kind", "role", "performedBy", "tool_event", "model"]:
        log(f"\ncounts of {c} (top 10): {short(df[c].value_counts(dropna=False).head(10).to_dict(), 600)}")

    log("")
    gap_report(df, "session_id", "entry_index", "created", ["kind"] if df["kind"].notna().any() else [])
    log("\nmodel-call duration (ms): " + quantiles(df["modelCallDurationMs"]))
    log("usage.time_in_ms: " + quantiles(df["time_in_ms"]))
    sub = df.dropna(subset=["completion_tokens", "time_in_ms"])
    sub = sub[(sub["completion_tokens"] > 0) & (sub["time_in_ms"] > 0)]
    if len(sub) > 50:
        r = np.corrcoef(np.log(sub["completion_tokens"]), np.log(sub["time_in_ms"]))[0, 1]
        log(f"A5 first look: corr(log completion_tokens, log time_in_ms) = {r:.3f} (n={len(sub)})")


if __name__ == "__main__":
    log(f"python {sys.version.split()[0]}, pandas {pd.__version__}, pyarrow {pa.__version__}")
    for fn in [swechat, tracecommons, agentlogs]:
        try:
            fn()
        except Exception as exc:
            import traceback
            log(f"\n!! {fn.__name__} failed: {type(exc).__name__}: {exc}")
            log(traceback.format_exc()[-1500:])
    log("\nDone. Send inspect_report_b.txt back.")
    _out.close()
