from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk (UTF-8)."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """1 if every expected string appears, 0.5 if only some do, 0 if none (or `expected` is empty).

    Both sides are NFC-normalized and casefolded. Plain substring match: it cannot tell a correct
    answer from one that lists the stale value next to the right one.
    """

    if not expected:
        return 0.0
    text = _norm(answer)
    found = sum(1 for item in expected if _norm(item) in text)
    if found == len(expected):
        return 1.0
    return 0.5 if found else 0.0


_HEDGES = ("không biết", "chưa có thông tin", "chưa biết", "không nhớ", "không rõ")


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline quality score in [0, 5]:

    quality = 3 * coverage + 1 * concise + 1 * confident, but 0 if no expected fact appears.
    - coverage: fraction of expected strings found (NFC + casefold)
    - concise: 1 if len(answer) <= 300 chars, decreasing linearly to 0 at 600 chars
    - confident: 1 if the answer contains no hedge such as "không biết" / "chưa có thông tin"
    A string-matching heuristic, not a semantic judgement: it cannot detect a wrong fact that
    happens to sit next to a right one.
    """

    if not expected or not (answer or "").strip():
        return 0.0
    text = _norm(answer)
    coverage = sum(1 for item in expected if _norm(item) in text) / len(expected)
    if coverage == 0:
        return 0.0
    concise = max(0.0, min(1.0, (600 - len(answer.strip())) / 300))
    confident = 0.0 if any(h in text for h in _HEDGES) else 1.0
    return round(min(5.0, 3 * coverage + concise + confident), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over many conversations with a fresh thread for every recall question.

    Token/prompt/compaction counters are summed over every training AND recall thread; memory growth
    is the profile size of all users after the suite minus before it. `expected_contains` is only
    passed to the scoring functions, never to the agent.
    """

    users = sorted({c["user_id"] for c in conversations})
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}::train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        for index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv['id']}::recall-{index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            recall_scores.append(recall_points(answer, item["expected_contains"]))
            quality_scores.append(heuristic_quality(answer, item["expected_contains"]))

    size_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Markdown table with the six required metrics."""

    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall "
        "| Response quality | Memory growth (bytes) | Compactions |"
        "\n|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [
        f"| {r.agent_name} | {r.agent_tokens_only} | {r.prompt_tokens_processed} | {r.recall_score:.2f} "
        f"| {r.response_quality:.2f} | {r.memory_growth_bytes} | {r.compactions} |"
        for r in rows
    ]
    return "\n".join([header, *lines])


def run_suite(conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    """Run Baseline and Advanced on the same conversations, each with brand-new temporary state."""

    rows = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix="memlab-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp) / "state")
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def main() -> None:
    """Run the Standard and Long-Context Stress suites and print one table for each."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    suites = (
        ("Standard benchmark", config.data_dir / "conversations.json"),
        ("Long-context stress benchmark", config.data_dir / "advanced_long_context.json"),
    )
    for title, path in suites:
        conversations = load_conversations(path)
        turns = sum(len(c["turns"]) for c in conversations)
        questions = sum(len(c.get("recall_questions", [])) for c in conversations)
        print(f"## {title} ({len(conversations)} conversations, {turns} turns, {questions} recall questions)\n")
        print(format_rows(run_suite(conversations, config)))
        print()


if __name__ == "__main__":
    main()
