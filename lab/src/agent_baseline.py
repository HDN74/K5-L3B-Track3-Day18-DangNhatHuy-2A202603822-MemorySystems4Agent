from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    merge_facts,
    sum_by_thread,
    thread_key,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting (offline path; live is optional bonus).

        Return contract: dict with `response` (str), plus `prompt_tokens` and `mode`.
        """

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is not implemented in the offline core.")
        return self._reply_offline(thread_id, message, user_id)

    def token_usage(self, thread_id: str) -> int:
        """Cumulative user + assistant tokens of one thread (all users that used this thread id)."""

        return sum_by_thread({k: v.token_usage for k, v in self.sessions.items()}, thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        """Total prompt context processed over all turns: the whole history is re-read every turn."""

        return sum_by_thread({k: v.prompt_tokens_processed for k, v in self.sessions.items()}, thread_id)

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "") -> dict[str, Any]:
        """Deterministic offline behavior with within-thread memory only.

        Facts are derived solely from the user messages of THIS thread (never persisted, never shared
        with other threads), so a fresh thread forgets everything.
        """

        session = self.sessions.setdefault(thread_key(user_id, thread_id), SessionState())
        session.messages.append({"role": "user", "content": message})
        # Prompt = whole thread history including the current user message (counted once).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(item["content"]))
        response = answer_from_facts(message, facts)

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
