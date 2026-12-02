from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: giá trị mới được GỘP vào giá trị cũ. Các field còn lại: giá trị mới THAY thế.
LIST_FIELDS = ("response_style", "interests")
MAX_LIST_ITEMS = 8


# ---------------------------------------------------------------------------
# Estimator (dùng chung cho cả hai agent, benchmark và compact memory)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ~4 ký tự / token, làm tròn lên. Chuỗi rỗng/chỉ khoảng trắng -> 0."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, -(-len(stripped) // 4))


def thread_key(user_id: str, thread_id: str) -> str:
    """Khoá nội bộ tách thread theo user, để hai user cùng tên thread không dùng chung lịch sử."""

    return f"{user_id}\x00{thread_id}"


def sum_by_thread(mapping: dict, thread_id: str) -> int:
    """Tổng giá trị của mọi khoá nội bộ thuộc `thread_id` (0 nếu thread chưa tồn tại)."""

    suffix = "\x00" + thread_id
    return sum(int(value) for key, value in mapping.items() if key.endswith(suffix))


# ---------------------------------------------------------------------------
# Persistent profile: User.md
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)
_RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)}


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: một file riêng cho mỗi user dưới `root_dir/<user>/User.md`."""

    root_dir: Path

    def _dir_name(self, user_id: str) -> str:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        user_id = unicodedata.normalize("NFC", user_id)
        # ID "sạch" (chữ thường, chữ-số, gạch) dùng nguyên văn; ID khác được chuẩn hoá + gắn hash
        # để vẫn duy nhất (kể cả hệ file không phân biệt hoa/thường) và không thể thoát khỏi root.
        if _SAFE_ID.fullmatch(user_id) and user_id == user_id.lower() and user_id not in _RESERVED_NAMES:
            return user_id
        slug = re.sub(r"[^\w\-]+", "_", user_id, flags=re.UNICODE).strip("_.")[:40] or "user"
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:10]
        return f"{slug}-{digest}"

    def path_for(self, user_id: str) -> Path:
        root = Path(self.root_dir)
        path = root / self._dir_name(user_id) / "User.md"
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.is_file():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))  # bytes: không bị đổi newline theo hệ điều hành
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0


_PROFILE_HEADER = "# User Profile"
_PROFILE_LINE = re.compile(r"^- (\w+): (.*)$")


def parse_profile(text: str) -> tuple[dict[str, str], list[str]]:
    """Tách `User.md` thành (fact có cấu trúc, các dòng khác cần giữ nguyên)."""

    facts: dict[str, str] = {}
    extras: list[str] = []
    for line in (text or "").splitlines():
        match = _PROFILE_LINE.match(line.strip())
        if match and match.group(1) in PROFILE_FIELDS:
            facts[match.group(1)] = match.group(2).strip()
        elif line.strip() and line.strip() != _PROFILE_HEADER:
            extras.append(line.rstrip())
    return facts, extras


def render_profile(facts: dict[str, str], extras: list[str] | None = None) -> str:
    lines = [_PROFILE_HEADER, ""]
    lines += [f"- {key}: {facts[key]}" for key in PROFILE_FIELDS if facts.get(key)]
    if extras:
        lines += ["", *extras]
    return "\n".join(lines) + "\n"


def _dedupe_items(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            result.append(item)
    # "bullet" chung chung là thừa khi đã có "3 bullet".
    if any(re.fullmatch(r"\d+ bullet", i.casefold()) for i in result):
        result = [i for i in result if i.casefold() != "bullet"]
    return result[:MAX_LIST_ITEMS]


def merge_facts(base: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Hợp nhất fact mới vào fact cũ: scalar -> thay thế (đính chính), list -> gộp không trùng."""

    merged = dict(base)
    for key, value in updates.items():
        if not value:
            continue
        if key in LIST_FIELDS and merged.get(key):
            items = [i.strip() for i in merged[key].split(",")] + [i.strip() for i in value.split(",")]
            merged[key] = ", ".join(_dedupe_items(items))
        else:
            merged[key] = value
    return merged


def apply_profile_updates(store: UserProfileStore, user_id: str, updates: dict[str, str]) -> bool:
    """Ghi fact mới vào `User.md` (giữ nội dung lạ đã có). Chỉ ghi khi nội dung thực sự đổi."""

    if not updates:
        return False
    current = store.read_text(user_id)
    facts, extras = parse_profile(current)
    merged = merge_facts(facts, updates)
    if merged == facts and current:
        return False
    store.write_text(user_id, render_profile(merged, extras))
    return True


# ---------------------------------------------------------------------------
# Trích fact từ lời khẳng định
# ---------------------------------------------------------------------------

_QUESTION_TAIL = re.compile(r"(phải không|đúng không|hay không|không nhỉ|không ạ|đúng chứ|chứ nhỉ)\s*[.!]*$", re.IGNORECASE)
_YESNO = re.compile(r"\bcó\b.*\bkhông\s*[.!]*$", re.IGNORECASE)
_WH_QUESTION = re.compile(r"\b(là gì|là ai|ở đâu|nghề gì|con gì|tên gì|như thế nào|ra sao)\b", re.IGNORECASE)

_CLAUSE_SPLIT = re.compile(r"\s*(?:[,;:]|\bchứ\b|\bnhưng\b|\bdù\b|\bmặc dù\b|\bthay vì\b)\s*", re.IGNORECASE)
_NEGATION = re.compile(r"(?:không|chưa|đừng|chẳng|hết)\b[^,.;]{0,12}$", re.IGNORECASE)
_SKIP_CLAUSE = re.compile(r"^(?:nếu|giả sử|giả dụ)\b", re.IGNORECASE)
_PLACE_NOISE = re.compile(
    r"họp|công tác|du lịch|đi chơi|ghé|bay ra|bay sang|thăm|ví dụ|trước đây|trước kia|trước đó|lúc đầu|"
    r"ngày xưa|đùa|nói vui|muốn|dự định|định chuyển|nhà cũ|quê",
    re.IGNORECASE,
)
_ROLE_NOISE = re.compile(
    r"đùa|nói vui|giỡn|ví dụ|trước đây|trước kia|lúc đầu|ngày xưa|giả sử|hay là|có thể|muốn|dự định|ước|hy vọng|từng",
    re.IGNORECASE,
)

_LOCATION_MARKER = re.compile(
    r"(?:\bở|\btại|\bsang|chuyển (?:về|đến|tới)|nơi ở(?: hiện tại)?(?: của mình)?(?: (?:vẫn|đã))? là)$",
    re.IGNORECASE,
)
_STRONG_PLACE = re.compile(
    r"(?:sống ở|đang ở|hiện ở|giờ ở|mình ở|tôi ở)\s+((?:[^\W\d_][\w]*)(?:\s+[^\W\d_][\w]*){0,2})", re.IGNORECASE
)

_ROLE_NOUNS = (
    r"engineer|developer|dev|manager|scientist|analyst|designer|architect|researcher|tester|administrator|"
    r"consultant|devops|sre|intern|lập trình viên|kỹ sư|giáo viên|giảng viên|bác sĩ|nhà phát triển|"
    r"chuyên viên|quản lý|teacher|doctor|nurse|lecturer|accountant"
)
_ROLE = re.compile(
    rf"(?:\blàm|\blà|\bsang|\bthành)\s+((?:[\w.#+\-]+\s+){{0,3}}?(?:{_ROLE_NOUNS})(?:\s+(?:phần mềm|dữ liệu|AI|ML))?)(?!\w)",
    re.IGNORECASE,
)
_ROLE_STOP = {"mình", "tôi", "làm", "là", "chứ", "không", "còn", "sang", "nữa", "một", "bạn", "thành", "giờ", "vẫn", "đang", "việc"}

_NAME = re.compile(r"(?:\btên(?: mình| tôi| tớ)?(?: hiện tại)? là|\bgọi (?:mình|tôi|tớ) là)\s+([^,.;:!?]+)", re.IGNORECASE)
_NAME_STOP = {"và", "hiện", "nhé", "nha", "đang", "ở", "làm", "rồi", "thì", "nhưng", "chứ", "ạ", "đấy"}
_NAME_BAD = {"gì", "ai", "nào", "sao"}

KNOWN_DRINKS = (
    "cà phê sữa đá", "cà phê sữa", "cà phê đen", "cà phê muối", "cà phê", "cafe", "trà sữa", "trà đào", "trà đá",
    "trà", "bạc xỉu", "nước cam", "sinh tố", "nước ép", "bia", "cacao",
)
KNOWN_FOODS = (
    "mì Quảng", "bún bò Huế", "bún bò", "bún chả", "bún riêu", "bún đậu", "phở", "cơm tấm", "cơm gà", "bánh mì",
    "bánh xèo", "bánh cuốn", "cao lầu", "hủ tiếu", "lẩu", "sushi", "pizza", "ramen",
)
KNOWN_PETS = ("corgi", "husky", "poodle", "chó", "mèo", "cún", "hamster", "thỏ", "vẹt", "cá", "rùa")


def _word_regex(words: tuple[str, ...]) -> re.Pattern[str]:
    ordered = sorted(words, key=len, reverse=True)
    return re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in ordered) + r")(?!\w)", re.IGNORECASE)


_DRINK_RE = _word_regex(KNOWN_DRINKS)
_FOOD_RE = _word_regex(KNOWN_FOODS)
_FOOD_CANON = {f.casefold(): f for f in KNOWN_FOODS}
_PET_RE = re.compile(
    r"(?:\bnuôi|\bcon|\bbé|\bchú)\s+(?:một\s+|1\s+)?(?:bé\s+|con\s+|chú\s+)?(" + "|".join(KNOWN_PETS) + r")(?!\w)"
    r"(?:\s+tên\s+([^\W\d_]\w*))?",
    re.IGNORECASE,
)
_GENERIC_DRINK = re.compile(r"đồ uống(?: yêu thích| ưa thích)?(?: của mình)?\s+là\s+([^,.;!?]+)", re.IGNORECASE)
_GENERIC_FOOD = re.compile(r"món ăn(?: yêu thích| ưa thích)?(?: của mình)?\s+là\s+([^,.;!?]+)", re.IGNORECASE)
_TRAILING_FILLER = re.compile(r"\s+(?:nhé|nha|ạ|đấy|nhỉ|rồi|như cũ|nhưng.*)$", re.IGNORECASE)

_INTEREST_TRIGGER = re.compile(r"(?:\bthích|\bquan tâm(?: nhiều)?(?: nhất)?(?: đến| tới)?|\bđam mê|\byêu thích)\s+(.+)$", re.IGNORECASE)
_TECH_CI = re.compile(
    r"(?<!\w)(python|java|javascript|typescript|golang|rust|c\+\+|mlops|devops|llm|nlp|rag|agent|backend|frontend|"
    r"machine learning|deep learning|cloud|kubernetes|docker|memory|benchmark|security|algorithm|data)(?!\w)",
    re.IGNORECASE,
)
_TECH_CS = re.compile(r"(?<!\w)(AI|ML|SQL|LLM|NLP|RAG)(?!\w)")

_STYLE_TRIGGER = re.compile(r"trả lời|style|phong cách|giải thích|câu trả lời|giữ câu", re.IGNORECASE)


def _is_question(sentence: str) -> bool:
    s = sentence.strip()
    return s.endswith("?") or bool(_QUESTION_TAIL.search(s) or _YESNO.search(s) or _WH_QUESTION.search(s))


def _extract_name(sentence: str) -> str | None:
    match = _NAME.search(sentence)
    if not match:
        return None
    words: list[str] = []
    for word in match.group(1).split():
        if word.casefold() in _NAME_STOP or len(words) >= 4:
            break
        words.append(word)
    if not words or words[0].casefold() in _NAME_BAD:
        return None
    return " ".join(words)


def _extract_location(clause: str) -> str | None:
    if _PLACE_NOISE.search(clause):
        return None
    found: str | None = None
    for place, pos in find_known_locations(clause):
        before = clause[:pos].rstrip()
        if _LOCATION_MARKER.search(before) and not _NEGATION.search(before):
            found = place
    if found is None:
        match = _STRONG_PLACE.search(clause)
        if match and not _NEGATION.search(clause[: match.start()]):
            words = match.group(1).split()
            keep: list[str] = []
            for word in words:
                if not word[0].isupper():
                    break
                keep.append(word)
            if keep:
                found = " ".join(keep)
    return found


def _extract_profession(clause: str) -> str | None:
    if _ROLE_NOISE.search(clause):
        return None
    found: str | None = None
    for match in _ROLE.finditer(clause):
        if _NEGATION.search(clause[: match.start()]):
            continue
        words = match.group(1).split()
        for idx in range(len(words) - 1, -1, -1):
            if words[idx].casefold() in _ROLE_STOP:
                words = words[idx + 1 :]
                break
        if words:
            found = " ".join(words)
    return found


def _clean_value(value: str) -> str:
    value = _TRAILING_FILLER.sub("", value.strip())
    return value.strip(" .,;")


def _extract_style(sentence: str) -> str | None:
    if not _STYLE_TRIGGER.search(sentence):
        return None
    low = sentence.casefold()
    items: list[str] = []
    if re.search(r"ngắn gọn|ngắn|gọn|súc tích", low):
        items.append("ngắn gọn")
    bullets = re.search(r"(\d+)\s*bullet", low)
    if bullets:
        items.append(f"{bullets.group(1)} bullet")
    elif "bullet" in low:
        items.append("bullet")
    example = re.search(r"ví dụ (thực chiến|thực tế)", low)
    if example:
        items.append(f"có ví dụ {example.group(1)}")
    if "trade-off" in low or "trade off" in low:
        items.append("nhấn trade-off")
    if "có cấu trúc" in low:
        items.append("có cấu trúc")
    return ", ".join(items) if items else None


def _extract_interests(sentence: str) -> str | None:
    match = _INTEREST_TRIGGER.search(sentence)
    if not match:
        return None
    items: list[str] = []
    for raw in re.split(r",|;|\bvà\b", match.group(1)):
        item = re.split(r"\s+(?:vì|để|khi|nên|cho|như)\s+", raw.strip(), maxsplit=1)[0].strip(" .")
        if item and len(item) <= 40 and (_TECH_CI.search(item) or _TECH_CS.search(item)):
            items.append(item)
    return ", ".join(_dedupe_items(items)) or None


def _extract_from_known(regex: re.Pattern[str], sentence: str, canon: dict[str, str] | None = None) -> str | None:
    last = None
    for match in regex.finditer(sentence):
        if _NEGATION.search(sentence[: match.start()]):
            continue
        value = match.group(1)
        last = canon.get(value.casefold(), value) if canon else value.casefold()
    return last


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích fact ổn định từ lời khẳng định; bỏ câu hỏi, nhiễu (đùa, nơi đi họp) và fact bị phủ định.

    Giá trị của `name`/`location`/... là chuỗi; `response_style`/`interests` là danh sách ngăn bởi dấu phẩy.
    Các câu được xử lý theo thứ tự nên đính chính ở câu sau thay thế fact ở câu trước.
    """

    updates: dict[str, str] = {}

    def put(key: str, value: str | None) -> None:
        if value:
            updates.update(merge_facts({k: v for k, v in updates.items() if k == key}, {key: value}))

    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        put("name", _extract_name(sentence))
        for clause in _CLAUSE_SPLIT.split(sentence):
            if not clause.strip() or _SKIP_CLAUSE.match(clause.strip()):
                continue
            put("location", _extract_location(clause))
            put("profession", _extract_profession(clause))
        put("response_style", _extract_style(sentence))
        put("interests", _extract_interests(sentence))

        generic_drink = _GENERIC_DRINK.search(sentence)
        if generic_drink:
            put("favorite_drink", _clean_value(generic_drink.group(1)))
        elif re.search(r"thích|uống", sentence, re.IGNORECASE):
            put("favorite_drink", _extract_from_known(_DRINK_RE, sentence))
        generic_food = _GENERIC_FOOD.search(sentence)
        if generic_food:
            put("favorite_food", _clean_value(generic_food.group(1)))
        elif re.search(r"thích|\băn\b|món", sentence, re.IGNORECASE):
            put("favorite_food", _extract_from_known(_FOOD_RE, sentence, _FOOD_CANON))
        pet = _PET_RE.search(sentence)
        if pet:
            kind, pet_name = pet.group(1).casefold(), pet.group(2)
            put("pet", f"{kind} tên {pet_name}" if pet_name and pet_name[0].isupper() else kind)
    return updates


# ---------------------------------------------------------------------------
# Trả lời từ fact (dùng chung để hai agent chỉ khác nhau ở phạm vi nhớ)
# ---------------------------------------------------------------------------

_ASK_PATTERNS = {
    "name": r"\btên\b",
    "location": r"\bở\b|nơi ở|sống|chỗ ở|địa chỉ|thành phố",
    "profession": r"nghề|công việc|làm gì|chức danh",
    "response_style": r"style|phong cách|kiểu trả lời|cách trả lời|trả lời (?:như|kiểu|ra sao|thế nào)|câu trả lời",
    "interests": r"quan tâm|sở thích|chủ đề|đam mê",
    "favorite_drink": r"đồ uống|uống",
    "favorite_food": r"món ăn|\bmón\b|ăn gì",
    "pet": r"nuôi|thú cưng|con gì|\bchó\b|\bmèo\b",
}
_GENERAL_ASK = re.compile(r"là ai|mô tả|tóm tắt|giới thiệu|biết mình", re.IGNORECASE)
_RECALL_VERB = re.compile(r"nhắc lại|nhớ lại|tóm tắt|cho mình biết|mô tả|kể lại", re.IGNORECASE)
_CONDITIONAL = re.compile(r"^(?:nếu|khi|sau|lát|mai|sẽ)\b|\b(?:nếu|sẽ)\b", re.IGNORECASE)


def is_recall_request(message: str) -> bool:
    """True if some sentence asks for stored information (question, or a recall verb not in a conditional)."""

    for sentence in split_sentences(message):
        if sentence.endswith("?") or _WH_QUESTION.search(sentence):
            return True
        if _RECALL_VERB.search(sentence) and not _CONDITIONAL.search(sentence):
            return True
    return False


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Câu trả lời xác định: chỉ nêu giá trị hiện tại của các field được hỏi, không lặp lại câu hỏi."""

    if not is_recall_request(message):
        return "Đã ghi nhớ."
    low = unicodedata.normalize("NFC", message).casefold()
    asked = [key for key, pattern in _ASK_PATTERNS.items() if re.search(pattern, low)]
    if not asked:
        asked = list(PROFILE_FIELDS) if _GENERAL_ASK.search(low) else ["name"]
        if _GENERAL_ASK.search(low):
            asked = [key for key in asked if key in facts] or ["name"]
    parts = []
    for key in asked:
        if facts.get(key):
            parts.append(f"{PROFILE_FIELDS[key]}: {facts[key]}.")
        else:
            parts.append(f"Mình chưa có thông tin về {PROFILE_FIELDS[key].lower()}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_FACTS_PREFIX = "Facts: "
_EARLIER_PREFIX = "Earlier: "
_DIGEST_CHARS = 60


def _digest(message: dict[str, str]) -> str:
    text = normalize_text(message.get("content", ""))
    if len(text) > _DIGEST_CHARS:
        text = text[: _DIGEST_CHARS - 1].rstrip() + "…"
    return f"{message.get('role', 'user')[:1].upper()}: {text}"


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    items: list[str] = []
    for line in (summary or "").splitlines():
        if line.startswith(_FACTS_PREFIX):
            for part in line[len(_FACTS_PREFIX):].split("; "):
                key, sep, value = part.partition("=")
                if sep and key in PROFILE_FIELDS:
                    facts[key] = value
        elif line.startswith(_EARLIER_PREFIX):
            items = [i for i in line[len(_EARLIER_PREFIX):].split(" | ") if i]
    return facts, items


def _summarize_with_previous(previous: str, messages: list[dict[str, str]], max_items: int) -> str:
    """Kế thừa summary cũ: gộp fact (mới thắng) và giữ `max_items` mục gần nhất của lịch sử bị nén."""

    facts, items = _parse_summary(previous)
    for message in messages:
        if message.get("role") == "user":
            facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
    user_msgs = [m for m in messages if m.get("role") == "user"] or list(messages)
    items = (items + [_digest(m) for m in user_msgs])[-max_items:]
    lines = []
    if facts:
        lines.append(_FACTS_PREFIX + "; ".join(f"{k}={facts[k]}" for k in PROFILE_FIELDS if k in facts))
    if items:
        lines.append(_EARLIER_PREFIX + " | ".join(items))
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: dòng fact ổn định + trích đoạn ngắn của tối đa `max_items` message user gần nhất."""

    return _summarize_with_previous("", messages, max_items)


@dataclass
class CompactMemoryManager:
    """Giữ `keep_messages` message gần nhất nguyên văn; phần cũ hơn được nén vào summary khi vượt ngưỡng."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def _tokens(self, thread: dict[str, object]) -> int:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self._tokens(thread) > self.threshold_tokens and len(messages) > keep:
            split = len(messages) - keep
            older, recent = messages[:split], messages[split:]
            thread["summary"] = _summarize_with_previous(str(thread["summary"]), older, 6)
            thread["messages"] = recent
            thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": list(thread["messages"]),  # type: ignore[arg-type]
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
