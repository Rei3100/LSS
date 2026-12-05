"""Open research that keeps the idle local AI busy: a topic backlog, queue refill and stored findings.

The backlog and the findings live in development state next to the idle queue, never in the
repository. Each topic becomes one research trial through Strata's MCP tool loop. A passing
answer is appended to the findings file, and its follow-up topics join the backlog one level
deeper, up to MAX_DEPTH, so finished research proposes the next research.

    python scripts/research_backlog.py --add "topic" ["topic" ...]
    python scripts/research_backlog.py --status
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import research_privacy
from scripts import strata_ledger

BACKLOG = "idle-local-ai-topics.json"
FINDINGS = "idle-local-ai-findings.jsonl"
MAX_DEPTH = 3
MAX_PENDING = 500
MAX_TOPIC_CHARS = 300
# Refill when fewer than this many jobs wait, adding up to REFILL_COUNT topics.
REFILL_BELOW = 6
REFILL_COUNT = 4
MODELS = ("general", "coder", "qwen4")
ANSWER_FORMAT = (
    "Return only JSON with these fields: summary (two to four sentences), findings (2 to 8 items, each an "
    "object with claim and sources, a list of the URLs you read with free__web_fetch in this run that "
    "support the claim), and follow_up_topics (0 to 5 short public research questions worth investigating "
    "next, each self-contained)."
)


def normal(topic):
    return " ".join(topic.casefold().split())


def acceptable(topic):
    if not isinstance(topic, str) or not topic.strip() or len(topic) > MAX_TOPIC_CHARS:
        return False
    try:
        research_privacy.check_research_task(topic)
    except ValueError:
        return False
    return True


def read_backlog(state):
    try:
        data = json.loads((state / BACKLOG).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"pending": [], "done": [], "next_model": 0}
    data.setdefault("pending", [])
    data.setdefault("done", [])
    data.setdefault("next_model", 0)
    return data


def write_backlog(state, data):
    path = state / BACKLOG
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(path)


def add_topics(state, topics, *, depth=0, origin="owner"):
    data = read_backlog(state)
    known = set(data["done"]) | {normal(item["topic"]) for item in data["pending"]}
    added = 0
    for topic in topics:
        key = normal(topic) if isinstance(topic, str) else None
        if not acceptable(topic) or key in known or len(data["pending"]) >= MAX_PENDING:
            continue
        data["pending"].append({"topic": " ".join(topic.split()), "depth": depth, "origin": origin})
        known.add(key)
        added += 1
    write_backlog(state, data)
    return added


def open_job(topic, depth, model, slug):
    output = f"trial-results/research-open-{slug}.json"
    return {
        "id": f"research-open-{slug}", "kind": "research", "engine": "strata-mcp", "model": model,
        "model_fixed": True, "topic": topic, "depth": depth, "max_tokens": 4096,
        "input": {"prompt": topic, "answer_format": ANSWER_FORMAT, "files": []},
        "outputs": [output],
        "check": {"argv": ["{python}", "-B", "scripts/idle_local_ai_checks.py", "research", "open", output]},
        "copy_files": ["scripts/idle_local_ai_checks.py"],
    }


def refill(queue, state, *, below=REFILL_BELOW, count=REFILL_COUNT):
    """Add open research topics to the queue when it runs low; return how many were added."""
    data = read_backlog(state)
    if not data["pending"] or len(queue.jobs()) >= below:
        return 0
    jobs = []
    while data["pending"] and len(jobs) < count:
        item = data["pending"].pop(0)
        if not acceptable(item["topic"]):
            continue
        model = MODELS[data["next_model"] % len(MODELS)]
        data["next_model"] += 1
        slug = f"{len(data['done']):05d}"
        data["done"].append(normal(item["topic"]))
        jobs.append(open_job(item["topic"], item.get("depth", 0), model, slug))
    if jobs:
        queue.add(jobs)
    write_backlog(state, data)
    return len(jobs)


def accept(state, job, record, answer):
    """Store a passing open-research answer and queue its follow-up topics one level deeper."""
    entry = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "topic": job["topic"],
        "depth": job.get("depth", 0), "model": record.get("model"), "trial": record.get("trial"),
        "summary": answer.get("summary"), "findings": answer.get("findings"),
        "follow_up_topics": answer.get("follow_up_topics", []),
        "fetched_urls": record.get("fetched_urls", []),
    }
    with (state / FINDINGS).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    depth = job.get("depth", 0) + 1
    if depth > MAX_DEPTH:
        return 0
    return add_topics(state, answer.get("follow_up_topics", []), depth=depth, origin=job["topic"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--add", nargs="+", metavar="TOPIC")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    state = strata_ledger.LEDGER.parent  # the idle queue's development state
    if args.add:
        print(f"added {add_topics(state, args.add)} of {len(args.add)} topics")
    data = read_backlog(state)
    findings = state / FINDINGS
    stored = sum(1 for _ in findings.open(encoding="utf-8")) if findings.is_file() else 0
    print(f"pending {len(data['pending'])}, started {len(data['done'])}, stored findings {stored}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
