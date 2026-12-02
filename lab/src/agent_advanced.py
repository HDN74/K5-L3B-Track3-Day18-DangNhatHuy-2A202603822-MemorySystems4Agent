from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    apply_profile_updates,
    estimate_tokens,
    extract_profile_updates,
    parse_profile,
    sum_by_thread,
    thread_key,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to the deterministic offline path (live mode is an optional bonus, not implemented).

        Returns a dict with `response` (str), `prompt_tokens` (int) and `mode`.
        """

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is not implemented in the offline core.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return sum_by_thread(self.thread_tokens, thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum_by_thread(self.thread_prompt_tokens, thread_id)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum_by_thread({key: self.compact_memory.compaction_count(key) for key in self.compact_memory.state}, thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path: extract -> persist -> append user -> measure -> answer -> append reply."""

        key = thread_key(user_id, thread_id)
        # 1-2. Extract stable facts and persist them (corrections replace old values in User.md).
        apply_profile_updates(self.profile_store, user_id, extract_profile_updates(message))
        # 3. Append the user message to compact memory (may compact older history).
        self.compact_memory.append(key, "user", message)
        # 4. Prompt = profile + summary + recent messages (current message is already in recent, counted once).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        # 5. Answer from the persisted profile (so it also works in a brand-new thread / instance).
        response = self._offline_response(user_id, thread_id, message)
        # 6. Append assistant reply and update counters.
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Tokens carried into one turn: User.md + compact summary + recent kept messages."""

        context = self.compact_memory.context(thread_key(user_id, thread_id))
        recent = sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        return estimate_tokens(self.profile_store.read_text(user_id)) + estimate_tokens(str(context["summary"])) + recent

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Answer from the persisted profile; questions never overwrite facts, only statements do."""

        facts, _ = parse_profile(self.profile_store.read_text(user_id))
        return answer_from_facts(message, facts)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
