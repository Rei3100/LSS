import json

import pytest

from scripts import idle_local_ai as subject
from scripts import idle_local_ai_checks as judge
from scripts import research_backlog as backlog


@pytest.fixture
def queue(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.json"
    subject.json_write(seeds, [])
    monkeypatch.setattr(subject, "SEEDS", seeds)
    return subject.Queue(tmp_path)


def test_backlog_keeps_new_public_topics_once(tmp_path):
    added = backlog.add_topics(tmp_path, [
        "Latest speculative decoding methods for llama.cpp",
        "latest  speculative decoding methods for LLAMA.cpp",
        r"Summarize C:\Synthetic\notes.txt",
        "",
        "x" * (backlog.MAX_TOPIC_CHARS + 1),
    ])
    assert added == 1
    assert [item["topic"] for item in backlog.read_backlog(tmp_path)["pending"]] == [
        "Latest speculative decoding methods for llama.cpp"]


def test_refill_adds_open_research_only_when_the_queue_runs_low(tmp_path, queue):
    backlog.add_topics(tmp_path, [f"Public topic number {index}" for index in range(6)])
    assert backlog.refill(queue, tmp_path, below=6, count=4) == 4
    jobs = queue.jobs()
    assert [job["model"] for job in jobs] == ["general", "coder", "qwen4", "general"]
    assert all(job["kind"] == "research" and job["engine"] == "strata-mcp" and job["model_fixed"]
               and job["explicitly_added"] and job["topic"].startswith("Public topic") for job in jobs)
    assert len({job["id"] for job in jobs}) == 4
    assert jobs[0]["check"]["argv"][-2:] == ["open", jobs[0]["outputs"][0]]
    assert backlog.refill(queue, tmp_path, below=4, count=4) == 0
    assert len(backlog.read_backlog(tmp_path)["pending"]) == 2


def test_accept_stores_findings_and_queues_follow_ups_up_to_the_depth_limit(tmp_path):
    answer = {"summary": "Two sentences.", "findings": [{"claim": "A", "sources": ["https://a.example/"]}],
              "follow_up_topics": ["Next public question", r"Read C:\Synthetic\private.txt"]}
    job = {"topic": "First topic", "depth": 0}
    assert backlog.accept(tmp_path, job, {"model": "m", "trial": "t", "fetched_urls": []}, answer) == 1
    stored = [json.loads(line) for line in (tmp_path / backlog.FINDINGS).read_text(encoding="utf-8").splitlines()]
    assert stored[0]["topic"] == "First topic" and stored[0]["findings"] == answer["findings"]
    assert backlog.read_backlog(tmp_path)["pending"] == [
        {"topic": "Next public question", "depth": 1, "origin": "First topic"}]
    deep = {"topic": "Deep topic", "depth": backlog.MAX_DEPTH}
    assert backlog.accept(tmp_path, deep, {}, dict(answer, follow_up_topics=["Even deeper"])) == 0


def test_open_topic_must_be_public_research():
    job = backlog.open_job("Public topic", 0, "general", "00000")
    subject.validate(job)
    with pytest.raises(ValueError, match="open research topic"):
        subject.validate(dict(job, topic=r"Read C:\Synthetic\x"))
    with pytest.raises(ValueError, match="open research topic"):
        subject.validate(dict(job, depth=-1))


A, B = "https://a.example/page", "https://b.example/page"


@pytest.mark.parametrize(("data", "code"), [
    ({"summary": "S", "findings": [{"claim": "one", "sources": [A]}, {"claim": "two", "sources": [B]}],
      "follow_up_topics": ["next"]}, 0),
    ({"summary": "S", "findings": [{"claim": "one", "sources": [A]}, {"claim": "two", "sources": [A]}]}, 1),
    ({"summary": "S", "findings": [{"claim": "one", "sources": [A]}, {"claim": "two", "sources": ["https://c.example/"]}]}, 1),
    ({"summary": "S", "findings": [{"claim": "one", "sources": [A]}]}, 1),
    ({"summary": "", "findings": [{"claim": "one", "sources": [A]}, {"claim": "two", "sources": [B]}]}, 1),
    ({"summary": "S", "findings": [{"claim": "one", "sources": [A]}, {"claim": "One", "sources": [B]}]}, 1),
    ({"summary": "S", "findings": [{"claim": "one", "sources": [A]}, {"claim": "two", "sources": [B]}],
      "follow_up_topics": ["t"] * 6}, 1),
])
def test_open_research_judge_requires_cited_pages_read_in_this_run(data, code):
    assert judge.research_verdict("open", data, [A, B], exact_urls=True)[0] == code
