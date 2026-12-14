"""Step 2 - build observable action streams and labelled gaps.

Observer model: an outside observer sees only ACTIONS (tool calls) and their times.
For each pair of consecutive actions in a session, the gap tau is labelled
    H  if at least one human prompt happened inside the gap (human-steered)
    A  otherwise (the agent went from one action to the next on its own)

Sources
  SWE-chat      main data   (read remotely, only small columns; cached locally)
  AgentLogs     second source of autonomous agents (Copilot cloud agent; 1-second timestamps)
  Trace Commons small external check (Claude Code sessions)

Run:     uv run python 02_build_events.py
Outputs: data/gaps_swechat.parquet, data/gaps_agentlogs.parquet, data/gaps_tracecommons.parquet,
         data/sessions_swechat.parquet, events_summary.txt   (send events_summary.txt back)

Re-running is cheap: the slow SWE-chat download is cached in data/events_swechat_raw.parquet.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

SWECHAT = "SALT-NLP/SWE-chat"
TRACE = "trace-commons/agent-traces"
AGENTLOGS = "risenlab/agentlogs"
OUT = Path("data")
RAW = Path("data_raw")
OUT.mkdir(exist_ok=True)
_ARGS = [a for a in sys.argv[1:] if a in {"swechat", "agentlogs", "tracecommons"}]
REPORT = Path("events_summary.txt" if not _ARGS else f"events_summary_{'_'.join(_ARGS)}.txt")
AGENTLOGS_MAX_BYTES = 2_000_000_000     # sample of AgentLogs shards, spread across the dataset
TEST_SHARE = 5                          # 1 in 5 repositories goes to the test split

api = HfApi()
fs = HfFileSystem()
_out = open(REPORT, "w")


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg, flush=True)
    _out.write(msg + "\n")
    _out.flush()


def section(title):
    log("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def quantiles(x):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "no data"
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return f"n={len(x):>8,}  p5={q[0]:8.2f}  p25={q[1]:8.2f}  med={q[2]:8.2f}  p75={q[3]:8.2f}  p95={q[4]:9.2f}"


# --------------------------------------------------------------------------
# Risk class of an action (own design choice, used by A4):
#   0 = read-only, 1 = changes local files / runs code, 2 = outside effect (git, packages, external services)
# --------------------------------------------------------------------------
READ_TOOLS = {"Read", "Grep", "Glob", "LS", "WebFetch", "WebSearch", "TodoWrite", "TodoRead",
              "TaskOutput", "NotebookRead", "view", "read_file", "grep", "glob", "search"}
WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit", "edit", "create", "str_replace_editor",
               "write_file", "apply_patch"}


def risk_class(tool, bash_cat):
    tool = "" if tool is None or (isinstance(tool, float) and np.isnan(tool)) else str(tool)
    bash_cat = "" if bash_cat is None or (isinstance(bash_cat, float) and np.isnan(bash_cat)) else str(bash_cat)
    if tool in READ_TOOLS:
        return 0
    if tool in WRITE_TOOLS:
        return 1
    if tool.lower() in {"bash", "shell", "run_in_terminal"}:
        return 2 if bash_cat in {"git", "package manager"} else 1
    if tool.startswith("mcp__"):
        return 0 if any(k in tool for k in ["get", "list", "search", "read"]) else 2
    return 1


def split_of(repo_id):
    h = int(hashlib.md5(str(repo_id).encode()).hexdigest(), 16)
    return "test" if h % TEST_SHARE == 0 else "train"


# --------------------------------------------------------------------------
# Core: from an event table to labelled action-to-action gaps
#   events columns: session_id, t (UTC timestamp), order (tie-breaker), kind in {action, prompt, other},
#                   tool_name, bash_category (optional)
# --------------------------------------------------------------------------
def build_gaps(ev):
    ev = ev.dropna(subset=["t"]).sort_values(["session_id", "t", "order"]).reset_index(drop=True)
    g = ev.groupby("session_id", sort=False)
    ev["is_action"] = (ev["kind"] == "action").astype(int)
    ev["is_prompt"] = (ev["kind"] == "prompt").astype(int)
    ev["seg"] = g["is_action"].cumsum()                       # actions seen so far (incl. this row)
    ev["dt_prev"] = g["t"].diff().dt.total_seconds()          # time since previous event of any kind
    ev["dt_next"] = -g["t"].diff(-1).dt.total_seconds()       # time until next event of any kind

    prompts = ev[ev["is_prompt"] == 1]
    seg_stats = prompts.groupby(["session_id", "seg"]).agg(
        n_prompts=("is_prompt", "sum"),
        human_wait_s=("dt_prev", "sum"),                      # idle time just before each prompt
    ).reset_index()

    acts = ev[ev["is_action"] == 1].copy()
    ga = acts.groupby("session_id", sort=False)
    acts["j"] = acts["seg"]                                   # action number 1, 2, 3, ...
    acts["gap_s"] = ga["t"].diff().dt.total_seconds()         # gap ending at this action
    acts["seg_prev"] = acts["j"] - 1                          # interval between action j-1 and j
    acts["prev_tool"] = ga["tool_name"].shift()
    acts["prev_bash"] = ga["bash_category"].shift()
    acts["prev_first_response_s"] = ga["dt_next"].shift()     # how long action j-1 waited for anything

    gaps = acts[acts["j"] > 1].merge(
        seg_stats.rename(columns={"seg": "seg_prev"}), on=["session_id", "seg_prev"], how="left")
    gaps["n_prompts"] = gaps["n_prompts"].fillna(0).astype(int)
    gaps["human_wait_s"] = gaps["human_wait_s"].fillna(0.0)
    gaps["label"] = np.where(gaps["n_prompts"] > 0, "H", "A")
    gaps["risk_next"] = [risk_class(a, b) for a, b in zip(gaps["tool_name"], gaps["bash_category"])]
    gaps["risk_prev"] = [risk_class(a, b) for a, b in zip(gaps["prev_tool"], gaps["prev_bash"])]
    keep = ["session_id", "j", "t", "gap_s", "label", "n_prompts", "human_wait_s", "prev_first_response_s",
            "tool_name", "prev_tool", "risk_prev", "risk_next"]
    return gaps[keep], ev


def describe_gaps(name, gaps, by=None):
    log(f"\n[{name}] gaps: {len(gaps):,}  sessions: {gaps['session_id'].nunique():,}")
    log(f"   negative gaps: {(gaps['gap_s'] < 0).mean():.2%}   zero gaps: {(gaps['gap_s'] == 0).mean():.2%}")
    for lab in ["A", "H"]:
        log(f"   label {lab}: {(gaps['label'] == lab).mean():6.1%}  gap_s  {quantiles(gaps.loc[gaps['label'] == lab, 'gap_s'])}")
    h = gaps[gaps["label"] == "H"]
    if len(h):
        log(f"   H only, human_wait_s (idle before the prompt): {quantiles(h['human_wait_s'])}")
    a = gaps[gaps["label"] == "A"]
    log(f"   A only, first response after previous action:  {quantiles(a['prev_first_response_s'])}")
    log("   A gaps by risk of next action (0 read / 1 local change / 2 outside effect):")
    for r in [0, 1, 2]:
        log(f"      risk {r}: {quantiles(a.loc[a['risk_next'] == r, 'gap_s'])}")
    if by is not None and by in gaps.columns:
        log(f"   by {by}:")
        for k, sub in gaps.groupby(by):
            log(f"      {str(k)[:22]:22s} H share {(sub['label'] == 'H').mean():5.1%}  "
                f"A gaps {quantiles(sub.loc[sub['label'] == 'A', 'gap_s'])}")


# --------------------------------------------------------------------------
# SWE-chat
# --------------------------------------------------------------------------
SW_COLS = ["session_id", "repo_id", "turn_number", "role", "turn_type", "tool_name", "bash_category",
           "model", "output_tokens", "timestamp"]


def download_swechat_events():
    cache = OUT / "events_swechat_raw.parquet"
    if cache.exists():
        log(f"using cached {cache}")
        return pq.read_table(cache)
    pf = pq.ParquetFile(fs.open(f"datasets/{SWECHAT}/conversations.parquet", "rb", block_size=16 * 1024 * 1024))
    n = pf.num_row_groups
    log(f"reading {n} row groups of conversations.parquet (columns: {SW_COLS}) ...")
    writer, t0, kept = None, time.time(), 0
    for i in range(n):
        tb = pf.read_row_group(i, columns=SW_COLS)
        role, ttype = tb.column("role"), tb.column("turn_type")
        mask = pc.and_(pc.is_valid(tb.column("timestamp")),
                       pc.is_in(role, value_set=pa.array(["user", "tool_use", "tool_result", "assistant"])))
        is_user = pc.equal(role, "user")
        mask = pc.and_(mask, pc.or_(pc.invert(is_user), pc.equal(ttype, "user_prompt")))
        tb = tb.filter(pc.fill_null(mask, False))
        kept += tb.num_rows
        if writer is None:
            writer = pq.ParquetWriter(cache, tb.schema)
        writer.write_table(tb.cast(writer.schema))
        if i % 50 == 0 or i == n - 1:
            el = time.time() - t0
            log(f"   row group {i + 1}/{n}  kept rows {kept:,}  elapsed {el / 60:.1f} min  "
                f"eta {el / (i + 1) * (n - i - 1) / 60:.1f} min")
    writer.close()
    return pq.read_table(cache)


def swechat():
    section("SWE-chat")
    df = download_swechat_events().to_pandas()
    log(f"events kept: {len(df):,}; sessions: {df['session_id'].nunique():,}; repos: {df['repo_id'].nunique():,}")
    ev = pd.DataFrame({
        "session_id": df["session_id"],
        "t": pd.to_datetime(df["timestamp"], utc=True),
        "order": df["turn_number"],
        "kind": np.select([df["role"] == "tool_use", df["role"] == "user"], ["action", "prompt"], "other"),
        "tool_name": df["tool_name"],
        "bash_category": df["bash_category"],
    })
    gaps, _ = build_gaps(ev)

    sess = pq.read_table(hf_hub_download(SWECHAT, "sessions.parquet", repo_type="dataset",
                                         local_dir=RAW / "swechat")).to_pandas()
    sess = sess[["session_id", "repo_id", "agent", "model", "kind", "prompt_count", "turn_count",
                 "tool_call_count", "duration_seconds", "agent_percentage", "session_success"]]
    sess = sess.rename(columns={"model": "session_model", "kind": "session_kind"})
    sess["split"] = sess["repo_id"].map(split_of)
    gaps = gaps.merge(sess[["session_id", "repo_id", "agent", "session_model", "split"]], on="session_id", how="left")

    per_sess = gaps.groupby("session_id").agg(n_gaps=("gap_s", "size"),
                                              h_share=("label", lambda s: (s == "H").mean())).reset_index()
    sess = sess.merge(per_sess, on="session_id", how="left")

    gaps.to_parquet(OUT / "gaps_swechat.parquet", index=False)
    sess.to_parquet(OUT / "sessions_swechat.parquet", index=False)

    describe_gaps("SWE-chat all", gaps, by="agent")
    for sp in ["train", "test"]:
        sub = gaps[gaps["split"] == sp]
        log(f"\n   split {sp}: gaps {len(sub):,}, sessions {sub['session_id'].nunique():,}, "
            f"repos {sub['repo_id'].nunique():,}, H share {(sub['label'] == 'H').mean():.1%}")
    s = sess.dropna(subset=["n_gaps"])
    log(f"\n   per session: gaps {quantiles(s['n_gaps'])}")
    log(f"   per session: H share {quantiles(s['h_share'])}")
    log(f"   sessions with no human prompt inside any gap: {(s['h_share'] == 0).mean():.1%}")
    log(f"   session harness (agent) counts: {sess['agent'].value_counts().head(8).to_dict()}")
    log(f"   session model counts: {sess['session_model'].value_counts().head(8).to_dict()}")
    long_a = gaps[(gaps["label"] == "A") & (gaps["prev_first_response_s"] > 60)]
    log(f"\n   A gaps where the previous action waited > 60 s for any response "
        f"(possible permission approval): {len(long_a):,} ({len(long_a) / max(1, (gaps['label'] == 'A').sum()):.1%} of A)")
    log(f"      their previous tools: {long_a['prev_tool'].value_counts().head(8).to_dict()}")


# --------------------------------------------------------------------------
# AgentLogs (Copilot cloud agent)
# --------------------------------------------------------------------------
def nested(arr, *path):
    for p in path:
        if not pa.types.is_struct(arr.type) or arr.type.get_field_index(p) < 0:
            return pa.nulls(len(arr))
        arr = pc.struct_field(arr, p)
    return arr


def agentlogs():
    section("AgentLogs (Copilot cloud agent, 1-second timestamps)")
    files = sorted((i.path, i.size) for i in api.list_repo_tree(AGENTLOGS, repo_type="dataset", recursive=True)
                   if getattr(i, "size", None) and i.path.startswith("agent_session_logs/")
                   and i.path.endswith(".parquet"))
    step = max(1, len(files) // 40)
    chosen, total = [], 0
    for p, s in files[::step]:
        if total + s > AGENTLOGS_MAX_BYTES:
            continue
        chosen.append(p)
        total += s
    log(f"using {len(chosen)} of {len(files)} shards ({total / 1e9:.2f} GB), spread across the dataset")
    parts = []
    for k, p in enumerate(chosen):
        local = hf_hub_download(AGENTLOGS, p, repo_type="dataset", local_dir=RAW / "agentlogs")
        t = pq.read_table(local, columns=["session", "entry_index", "data"])
        data = t.column("data").combine_chunks()
        parts.append(pd.DataFrame({
            "session_id": nested(t.column("session").combine_chunks(), "id").to_pandas(),
            "order": t.column("entry_index").to_pandas(),
            "t": pd.to_datetime(nested(data, "created").to_pandas(), utc=True, errors="coerce"),
            "role": nested(data, "role").to_pandas(),
            "model": nested(data, "model").to_pandas(),
        }))
        if k % 10 == 0:
            log(f"   shard {k + 1}/{len(chosen)}")
    df = pd.concat(parts, ignore_index=True)
    log(f"rows: {len(df):,}; sessions: {df['session_id'].nunique():,}; with time: {df['t'].notna().mean():.1%}")
    for r in ["tool", "user"]:
        log(f"   rows with role={r} that have their own time: {df.loc[df['role'] == r, 't'].notna().mean():.1%}")
    # Tool and user rows often carry no time of their own. A tool runs right after the model call
    # that requested it, so each row takes the time of the closest earlier timed row in the session
    # (then the closest later one, for rows at the very start). Resolution stays 1 second.
    df = df.sort_values(["session_id", "order"]).reset_index(drop=True)
    df["own_time"] = df["t"].notna()
    df["t"] = df.groupby("session_id")["t"].ffill()
    df["t"] = df.groupby("session_id")["t"].bfill()
    log(f"   after filling from neighbouring rows: with time {df['t'].notna().mean():.1%}")
    log(f"role counts: {df['role'].value_counts(dropna=False).head(6).to_dict()}")
    df["kind"] = np.select([df["role"] == "tool", df["role"] == "user"], ["action", "prompt"], "other")
    df["tool_name"] = "tool"
    df["bash_category"] = None
    gaps, _ = build_gaps(df[["session_id", "t", "order", "kind", "tool_name", "bash_category"]])
    model_by_sess = df.dropna(subset=["model"]).groupby("session_id")["model"].agg(lambda s: s.mode().iat[0])
    gaps["model"] = gaps["session_id"].map(model_by_sess)
    gaps.to_parquet(OUT / "gaps_agentlogs.parquet", index=False)
    describe_gaps("AgentLogs", gaps, by="model")


# --------------------------------------------------------------------------
# Trace Commons (Claude Code)
# --------------------------------------------------------------------------
def tracecommons():
    section("Trace Commons (Claude Code sessions)")
    paths = [i.path for i in api.list_repo_tree(TRACE, repo_type="dataset", recursive=True)
             if getattr(i, "size", None) and i.path.startswith("sessions/claude_code/") and i.path.endswith(".jsonl")]
    rows = []
    for p in paths:
        local = hf_hub_download(TRACE, p, repo_type="dataset", local_dir=RAW / "tracecommons")
        sid = Path(p).stem
        for k, line in enumerate(Path(local).read_text().splitlines()):
            if not line.strip():
                continue
            e = json.loads(line)
            ts, typ = e.get("timestamp"), e.get("type")
            content = (e.get("message") or {}).get("content") if isinstance(e.get("message"), dict) else None
            kind, tool = "other", None
            if typ == "assistant" and isinstance(content, list):
                tools = [c.get("name") for c in content if isinstance(c, dict) and c.get("type") == "tool_use"]
                if tools:
                    kind, tool = "action", tools[0]
            elif typ == "user":
                if isinstance(content, str):
                    kind = "prompt"
                elif isinstance(content, list):
                    types = {c.get("type") for c in content if isinstance(c, dict)}
                    if "tool_result" not in types and "text" in types:
                        kind = "prompt"
            rows.append((sid, ts, k, kind, tool))
    ev = pd.DataFrame(rows, columns=["session_id", "t", "order", "kind", "tool_name"])
    ev["t"] = pd.to_datetime(ev["t"], utc=True, errors="coerce", format="mixed")
    ev["bash_category"] = None
    log(f"sessions: {ev['session_id'].nunique()}, events: {len(ev):,}, kinds: {ev['kind'].value_counts().to_dict()}")
    gaps, _ = build_gaps(ev)
    gaps.to_parquet(OUT / "gaps_tracecommons.parquet", index=False)
    describe_gaps("Trace Commons", gaps)


if __name__ == "__main__":
    log(f"python {sys.version.split()[0]}, pandas {pd.__version__}, pyarrow {pa.__version__}")
    parts = {"swechat": swechat, "agentlogs": agentlogs, "tracecommons": tracecommons}
    chosen = [parts[a] for a in sys.argv[1:] if a in parts] or list(parts.values())
    for fn in chosen:
        try:
            fn()
        except Exception as exc:
            import traceback
            log(f"\n!! {fn.__name__} failed: {type(exc).__name__}: {exc}")
            log(traceback.format_exc()[-2000:])
    log("\nDone. Send events_summary.txt back.")
    _out.close()
