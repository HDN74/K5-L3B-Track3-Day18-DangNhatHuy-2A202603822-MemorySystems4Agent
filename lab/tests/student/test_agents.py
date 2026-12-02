from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)


def make_config(tmp_path: Path):
    """Isolated config: state inside tmp_path and a low compact threshold so compaction happens fast."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def ask(agent, user: str, thread: str, message: str) -> str:
    return norm(agent.reply(user, thread, message)["response"])


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """`User.md` can be created, rewritten, edited exactly once, and stays isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("ghost") == ""  # unknown user: empty default, no file created
    assert not store.path_for("ghost").exists()

    path = store.write_text("lan", "Nơi ở: Huế. Quê: Huế.")
    assert path.is_file() and path.name == "User.md"
    assert store.read_text("lan") == "Nơi ở: Huế. Quê: Huế."

    assert store.edit_text("lan", "Huế", "Đà Lạt") is True
    assert store.read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."  # only the first occurrence changed
    assert store.edit_text("lan", "không có chuỗi này", "x") is False
    assert store.read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."

    store.write_text("khoa", "Nha Trang")
    assert store.read_text("lan") != store.read_text("khoa")
    assert store.file_size("khoa") == len("Nha Trang".encode("utf-8"))

    # Persistent: a brand new store object reads the same file.
    assert UserProfileStore(tmp_path / "profiles").read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."

    # Unsafe ids can never escape the root; distinct valid ids never share a file.
    for bad in ("../../outside", "..\\outside", "C:/outside"):
        try:
            resolved = store.path_for(bad).resolve()
        except ValueError:
            continue
        assert resolved.is_relative_to((tmp_path / "profiles").resolve())
    assert store.path_for("User_A") != store.path_for("user_a")


def test_compact_trigger(tmp_path: Path) -> None:
    """Long threads compact: recent messages stay verbatim, older content moves into a summary."""

    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("t", "user", "Mình tên là Ngọc An.")
    for index in range(12):
        manager.append("t", "user", f"Bối cảnh kỹ thuật dài để ép compact xảy ra {index}. " * 8)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2 and ctx["compactions"] == manager.compaction_count("t")
    assert len(ctx["messages"]) == config.compact_keep_messages
    assert "11." in ctx["messages"][-1]["content"] and "10." in ctx["messages"][-2]["content"]  # exact recent kept
    assert "ngọc an" in norm(ctx["summary"])  # earlier stable fact survives repeated compaction
    assert estimate_tokens(ctx["summary"]) < 12 * 80  # summary is far smaller than the history it replaced

    # A thread that never crosses the threshold is not compacted and is not affected by other threads.
    manager.append("other", "user", "Xin chào")
    assert manager.compaction_count("other") == 0
    assert manager.context("other")["summary"] == ""

    # The same thread name used by two users must not share state in the agent.
    agent = AdvancedAgent(config, force_offline=True)
    for _ in range(8):
        agent.reply("u1", "shared", "Nội dung rất dài để compact. " * 10)
    agent.reply("u2", "shared", "Xin chào")
    assert agent.compact_memory.compaction_count("u2\x00shared") == 0
    assert agent.compaction_count("shared") == agent.compact_memory.compaction_count("u1\x00shared") > 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced recalls after a restart in a new thread; Baseline forgets; corrections and noise are handled."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    intro = "Mình tên là Lan Anh. Mình đang sống ở Nha Trang."
    advanced.reply("lan", "session-1", intro)
    baseline.reply("lan", "session-1", intro)
    assert advanced.memory_file_size("lan") > 0 and baseline.memory_file_size("lan") == 0

    # Baseline: remembers inside the thread, forgets in a new thread.
    assert "lan anh" in ask(baseline, "lan", "session-1", "Mình tên gì?")
    assert "lan anh" not in ask(baseline, "lan", "session-2", "Mình tên gì?")

    # Advanced: new instance + new thread still recalls, and does not leak another user's profile.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = ask(restarted, "lan", "session-2", "Tên mình và nơi mình đang sống là gì?")
    assert "lan anh" in answer and "nha trang" in answer
    restarted.reply("khoa", "k1", "Mình tên là Minh Khoa. Mình ở Hải Phòng.")
    answer = ask(restarted, "lan", "session-3", "Mình tên gì và ở đâu?")
    assert "minh khoa" not in answer and "hải phòng" not in answer

    # Correction + noise (a joke and a meeting city) + question must not overwrite the real facts.
    for text in (
        "Mình làm backend engineer. Mình đang ở Đà Nẵng.",
        "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.",
        "Hà Nội chỉ là nơi mình đi họp, mình không sống ở đó.",
        "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer.",
        "Mình có sống ở Đà Nẵng không?",
    ):
        restarted.reply("an", "learn", text)
    answer = ask(restarted, "an", "fresh", "Hiện tại mình ở đâu và làm nghề gì?")
    assert "huế" in answer and "backend engineer" in answer
    for stale in ("đà nẵng", "hà nội", "product manager"):
        assert stale not in answer

    # Extraction itself: questions yield nothing, statements yield the fact.
    assert extract_profile_updates("Mình đang ở Huế phải không?") == {}
    assert extract_profile_updates("Mình đang sống ở Huế.")["location"] == "Huế"


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """On a long thread Advanced processes far fewer prompt tokens than Baseline, yet keeps the facts."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    opener = "Mình tên là Ngọc An và mình làm MLOps engineer."
    baseline.reply("reader", "long", opener)
    advanced.reply("reader", "long", opener)
    for index in range(30):
        text = ("Tin tức kỹ thuật và bối cảnh dài về một hệ thống phần mềm. " * 8) + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    base_prompt, adv_prompt = baseline.prompt_token_usage("long"), advanced.prompt_token_usage("long")
    assert 0 < adv_prompt < base_prompt / 3
    # Conversation tokens are counted the same way for both, so the saving comes from compaction only.
    assert abs(baseline.token_usage("long") - advanced.token_usage("long")) < 0.05 * baseline.token_usage("long")
    # Compaction did not throw the facts away: still available from a brand-new thread.
    assert "ngọc an" in ask(advanced, "reader", "fresh", "Mình tên gì?")
