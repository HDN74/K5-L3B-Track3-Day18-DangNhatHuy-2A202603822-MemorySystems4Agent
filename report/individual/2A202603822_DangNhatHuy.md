# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Đặng Nhật Huy
- MSSV: 2A202603822
- Link repo và commit code đã chạy: commit `731bc10` (code và log trong `lab/results/` chạy trên đúng code của commit này); link repo: https://github.com/HDN74/K5-L3B-Track3-Day18-DangNhatHuy-2A202603822-MemorySystems4Agent
- Python 3.14.8, pytest 9.2.0, Windows 10. Cài `python -m pip install -r lab/config/requirements.txt`; chạy các lệnh trong `docs/SUBMISSION.md`.

## Thiết kế CP1–CP3

**Ba lớp nhớ.** (1) Short-term: danh sách message của từng thread (Baseline: `SessionState.messages`; Advanced: `CompactMemoryManager`). (2) Persistent: `User.md` mỗi user, đọc/ghi qua `UserProfileStore`. (3) Compact: summary của phần lịch sử cũ trong thread dài.

- **Estimator** `estimate_tokens` (`memory_store.py`): `ceil(len(strip)/4)`, 0 cho chuỗi rỗng/khoảng trắng, ≥1 cho chuỗi có nội dung. Cả hai agent, compact manager và benchmark dùng chung.
- **`UserProfileStore`:** `root/<user>/User.md`. ID chỉ gồm chữ thường/số/`-`/`_` dùng nguyên văn; ID khác được chuẩn hóa và gắn hash SHA-256 (10 ký tự) nên `../../outside`, `C:/x`, `User_A` vs `user_a` không thoát root và không dùng chung file; có kiểm tra `resolve().is_relative_to(root)`. Ghi/đọc bằng bytes UTF-8 để Windows không đổi newline. `edit_text` thay đúng lần xuất hiện đầu và trả bool.
- **Định dạng hồ sơ:** markdown có cấu trúc `- name: …`, `- location: …`… theo `PROFILE_FIELDS`; dòng lạ do người dùng tự ghi vào `User.md` được giữ nguyên khi cập nhật (`parse_profile`/`render_profile`/`apply_profile_updates`). Chỉ ghi lại file khi nội dung thật sự đổi.
- **Trích fact** `extract_profile_updates`: tách câu, bỏ câu hỏi (dấu `?`, "phải không", "có … không", "là gì/ở đâu"…); mỗi câu tách thành mệnh đề (dấu phẩy, `chứ`, `nhưng`, `dù`). Nơi ở chỉ nhận khi địa danh đứng sau dấu hiệu như "ở", "sang", "chuyển về", "nơi ở … là" và mệnh đề không có phủ định ngay trước ("không còn ở Đà Nẵng") hay nhiễu (họp, công tác, câu đùa, ví dụ cũ, "muốn"…). Nghề: "làm/là/sang + [≤3 từ] + danh từ nghề" (engineer, manager, developer, kỹ sư…), cũng loại phủ định và nhiễu theo từng mệnh đề — nên "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer" chỉ giữ vế sau. Correction: giá trị scalar mới thay thế giá trị cũ; `response_style` và `interests` được gộp không trùng.
- **Compact** (`CompactMemoryManager`): sau mỗi `append`, nếu `tokens(summary)+tokens(messages) > threshold` và còn message cũ hơn `keep_messages` thì nén phần cũ và giữ nguyên `keep_messages` message cuối; counter chỉ tăng khi thật sự nén. Summary gồm dòng `Facts:` (fact ổn định trích từ message user cũ, gộp với summary trước, fact mới thắng) và dòng `Earlier:` (tối đa 6 trích đoạn 60 ký tự) nên kích thước bị chặn dù lịch sử dài, vẫn kế thừa summary cũ qua các lần nén.
- **Baseline** (`agent_baseline.py`): lịch sử theo (user, thread); fact chỉ suy ra từ message user của chính thread đó nên thread mới quên; không tạo file. Prompt mỗi lượt = toàn bộ lịch sử thread + message hiện tại (đúng một lần).
- **Advanced** (`agent_advanced.py`): trích fact → ghi `User.md` → append user → đo prompt (`User.md` + summary + recent, gồm message hiện tại một lần) → trả lời từ `User.md` (đọc lại từ đĩa, không từ RAM) → append assistant → cộng counter. Câu trả lời (`answer_from_facts`) chỉ nêu giá trị hiện tại của các field được hỏi và không lặp lại câu hỏi, nên không liệt kê cả giá trị cũ lẫn mới.
- **Tách user/thread:** khóa nội bộ là `(user_id, thread_id)`, nên hai user cùng tên thread không dùng chung lịch sử/counter; các counter công khai nhận `thread_id` và cộng qua mọi user dùng tên thread đó.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (chạy hai lần, hai output giống hệt từng byte).

**Standard** (10 conversation, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2365 | 9995 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2380 | 18518 | 1.00 | 5.00 | 364 | 0 |

**Long-Context Stress** (1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2655 | 21643 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2658 | 8534 | 1.00 | 5.00 | 241 | 8 |

- **Recall:** chuẩn hóa NFC + `casefold()`, mỗi câu 1 (đủ chuỗi kỳ vọng) / 0.5 (một phần) / 0 (không có; expected rỗng cũng 0), lấy trung bình.
- **Quality (0–5):** `3·coverage + concise + confident`, bằng 0 nếu không có chuỗi kỳ vọng nào xuất hiện; coverage = tỷ lệ chuỗi kỳ vọng tìm thấy; concise = 1 nếu ≤300 ký tự, giảm tuyến tính về 0 ở 600 ký tự; confident = 1 nếu không có cụm né tránh ("không biết", "chưa có thông tin"…). Đây chỉ là heuristic so khớp chuỗi, không phải đánh giá ngữ nghĩa.
- **Phạm vi đếm:** agent tokens = user + assistant mọi lượt (gồm recall); prompt = tổng context thực dùng mỗi lượt; compactions và tokens cộng trên mọi training thread và mọi recall thread (mỗi câu recall một thread mới); memory growth = tổng size `User.md` của các user sau trừ trước. `expected_contains` chỉ đi vào hàm chấm.
- **State sạch:** mỗi suite × mỗi agent dùng `TemporaryDirectory` mới (`dataclasses.replace(config, state_dir=…)`), tự xóa khi xong.

## Phân tích và test CP5

- **Recall qua instance mới:** Advanced đọc lại `User.md` từ đĩa nên instance/thread mới vẫn trả đúng; Baseline giữ lịch sử trong thread nên ở thread recall mới điểm 0.
- **Ngắn vs dài:** Ở Standard mỗi thread chỉ ~10 lượt, dưới ngưỡng 600 token, nên không compact lần nào; Advanced còn tốn thêm prompt (18518 so với 9995) vì mỗi lượt đọc cả `User.md` (đặc biệt ở 14 thread recall, vốn ngắn). Ở Stress, 16 message rất dài khiến Baseline xử lý lại cả lịch sử mỗi lượt (21643) còn Advanced nén 8 lần xuống 8534 (~60% ít hơn) mà vẫn recall đủ. Số token hội thoại gần như bằng nhau (chênh vài token do câu trả lời khác độ dài), nên phần chênh prompt đến từ compact, không phải từ việc bớt nói.
- **Memory growth:** 364 byte (10 conversation, 1 user) và 241 byte (stress); hồ sơ có cấu trúc, gộp list và chặn ở 8 mục nên không phình theo số lượt. Compact có giá: summary chỉ giữ fact ổn định và trích đoạn 60 ký tự, nên chi tiết tin tức (số năm, mức xác suất) bị mất — thử nghiệm stress chỉ chứng minh giữ được fact hồ sơ, không chứng minh summary giữ mọi nội dung.
- **Giới hạn:** recall bằng so khớp chuỗi không bắt được câu trả lời chứa cả fact đúng lẫn sai (đã chặn bằng cách chỉ trả giá trị hiện tại, và test correction kiểm tra giá trị cũ không xuất hiện); trích fact dựa trên quy tắc nên chỉ phủ các cách diễn đạt đã liệt kê (danh sách địa danh của `vi_text`, danh từ nghề, món/đồ uống/thú cưng đã biết); mô phỏng offline không đo chất lượng LLM thật hay hóa đơn API; estimator 4 ký tự/token chỉ là xấp xỉ.
- **Bốn test cá nhân** (`lab/tests/student/test_agents.py`): (1) `test_user_markdown_read_write_edit` — tạo/ghi/sửa một lần/không tìm thấy, tách user, đọc lại bằng store mới, ID nguy hiểm không thoát root; (2) `test_compact_trigger` — recent giữ nguyên, summary giữ fact sau nhiều lần nén, thread khác không bị ảnh hưởng, hai user cùng tên thread không chung state; (3) `test_cross_session_recall` — Baseline quên/Advanced nhớ sau khi tạo instance mới, không lẫn user, correction/câu đùa/nơi đi họp/câu hỏi không ghi đè, giá trị cũ không xuất hiện trong câu trả lời; (4) `test_compact_reduces_prompt_load_on_long_thread` — prompt Advanced < 1/3 Baseline, token hội thoại tương đương, fact còn sau nén. Log: `lab/results/pytest-core.txt` (27 passed), `lab/results/pytest-student.txt` (4 passed); chạy toàn bộ: 51 passed.
- **Lỗi đã tìm và sửa:** trong lần chạy benchmark đầu, recall Stress chỉ đạt 0.67: câu "Sang thread mới rồi, nhắc lại giúp mình tên, …" bị coi là câu khẳng định (chỉ nhận động từ "nhắc lại" khi đứng đầu câu) nên Advanced trả "Đã ghi nhớ." Sửa `is_recall_request` để nhận động từ ở bất kỳ vị trí nào trừ câu điều kiện (nếu/khi/sẽ…); sau đó Stress đạt 1.00, các test vẫn pass.

## Bonus và tự đánh giá

Không thực hiện bonus (B1 confidence threshold, B2 memory decay, B3 live mode); bonus tự chấm 0/10.

Tự chấm bắt buộc: C1 5/5, C2 10/10, C3 14/15, C4 10/10, C5 15/15, C6 9/10, C7 10/10, C8 10/10, C9 5/5, C10 9/10 — tổng **97/100**.

Phần còn thiếu / hạn chế: (1) summary chỉ giữ fact hồ sơ và trích đoạn ngắn nên mất chi tiết tin tức khi compact; (2) trích fact bằng quy tắc, chỉ phủ các cách diễn đạt và danh sách địa danh/món/đồ uống/thú cưng đã định nghĩa; (3) chưa làm entity extraction cho fact ngoài các field có sẵn; (4) `_maybe_build_langchain_agent` (live) giữ `NotImplementedError` vì thuộc bonus.

## AI, tài liệu tham khảo và khó khăn

- **AI:** dùng AI hỗ trợ viết code `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, bốn test và bản nháp báo cáo; số liệu trong báo cáo lấy từ log chạy thật. Bổ sung: bạn đã đọc, hiểu và tự kiểm chứng từng phần.
- **Nguồn:** `docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md` của đề; dataset `lab/raw-data/`.
- **Quyết định thiết kế:** khóa thread theo (user, thread) để không lẫn user; summary kiểu "Facts + Earlier" có kích thước bị chặn; trích fact theo mệnh đề để xử lý đính chính và nhiễu cùng một câu.
- **Lưu ý khi tái hiện:** log trong `lab/results/` được chạy trên repo thật sau khi `check_frozen.py` báo OK (39/39); benchmark chạy hai lần cho output giống hệt. Cần ghi commit đã chạy ở mục đầu báo cáo sau khi commit.
