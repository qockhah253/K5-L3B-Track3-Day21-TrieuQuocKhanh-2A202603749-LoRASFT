# LAB 21 · Báo cáo (1 trang)

Nhóm: Cá nhân — Triệu Quốc Khánh (`2A202603749`) · Máy: Local Windows GPU (`NVIDIA GeForce RTX 3050 Laptop GPU` 4 GB, `bf16`) · Adapter: `live` do cá nhân tự train trên máy local
Đường: `LogiX` (mặc định: train Contract A `tool`, đo regression Contract B `sql`) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-TrieuQuocKhanh-2A202603749-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: `<DÁN_LINK_GOOGLE_DRIVE_HOẶC_HF_CHỨA_ADAPTER_VÀ_GGUF_TẠI_ĐÂY>` (file local đã đóng gói sẵn tại `out/upload_drive/`) · Công cụ AI đã dùng: Google Antigravity (hỗ trợ thiết lập môi trường `.venv` CUDA, chạy pipeline thực nghiệm và rà soát đối chiếu số liệu)

## 1 · Mask audit
Ở chế độ `decision` (mẫu `A-0002`, quyết định `3/4`), chỉ đúng **37 / 1,194 token (`3.1%`)** thuộc quyết định gọi tool cuối cùng `<tool_call>…</tool_call><|im_end|>` được tính loss; trên toàn tập train Contract A (`1,040` dòng), tỷ lệ token mang loss là **34,400 / 1,118,648 (`3.08%`)**. Toàn bộ phần ngữ cảnh phía trước — gồm system prompt + schema 6 tool, câu hỏi user, các lượt gọi tool trước, mọi khối `<tool_response>`, và prefix mở lượt cuối `<|im_start|>assistant\n<think>\n\n</think>\n\n` — đều bị mask bằng `-100`. Việc loại bỏ `<tool_response>` khỏi loss là bắt buộc vì kết quả tool do môi trường SQLite trả về chứ không phải văn bản model được sinh (nếu tính loss như `--mode everything` với `1,194/1,194` token thì model sẽ học thói quen tự bịa observation giả), đồng thời tách mỗi quyết định thành một dòng riêng giúp inference prompt (`add_generation_prompt=True`) luôn là prefix khớp tuyệt đối với chuỗi huấn luyện (`1/4` lượt nếu render gộp cả trajectory).

## 2 · Train
Config: `r = 16`, `α = 32`, `dropout = 0.05`, `target_modules = all-linear` (`10,092,544 / 606,142,464` tham số = `1.67%`), `lr = 2e-4` (cosine, `warmup_steps = 10`), `epochs = 1.0`, `per_device_batch = 2 × grad_accum = 4` (`effective_batch = 8`), `bf16` · rows: **1,040** (từ pool `1,058` → lọc verdict PASS còn `782` → khử trùng còn `727` trajectory, tách cứng theo `task_id` không rò rỉ dev vào train) · thời gian: **18.7** phút (`1,122s`, `130` bước).
Training loss giảm nhanh từ `0.6817` (step 5) xuống quanh `0.001–0.005` ở cuối epoch (trung bình `0.0639`), nhưng cross-entropy loss trên tập train chỉ đo mức khớp xác suất token theo teacher-forcing chứ không đảm bảo model tuân thủ đúng quy trình gọi nhiều bước hay đạt trạng thái DB cuối đúng trên các dev task chưa từng thấy.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3, N = 60 task/contract)

| | prompt | pass^1 | pass^k | format | prompt tok/call | tokens / solved | label |
|---|---|---|---|---|---|---|---|
| base (zero-shot) | zero | 0.12 | 0.08 (0.0833) | 1.00 | 947 | 14468 | live |
| base (prompt tốt nhất) | few (4 ví dụ) | 0.29 | **0.27** (0.2667) | 1.00 | 1918 | 13706 | live |
| adapted (`adapters/n21-lora`) | zero | 0.98 | **0.97** (0.9667) | 1.00 | 1055 | 3445 | live |
| regression: contract còn lại (`sql`) | base (few) → adapted (few) | 0.26 → 0.41 | **0.15 → 0.32** (0.1500 → 0.3167, `Δ = +0.1667`) | 0.67 → 0.99 | 471 → 471 | 1971 → 1255 | live |

Kết luận: LoRA SFT trên `Qwen3-0.6B` ở chế độ `zero-shot` **thắng áp đảo** baseline prompt mạnh nhất của base (`few-shot`): trên Contract A (`tool`), `pass^3` tăng từ **0.27 lên 0.97** (`58/60` task giải đúng ở cả 3/3 lượt) đồng thời giảm **4.0×** chi phí token cho mỗi lượt giải được (`13,706 → 3,445` tok/solved) nhờ chuyển tri thức ví dụ vào trọng số LoRA (`1,918 → 1,055` prompt tok/call) và giảm mạnh số lượt thất bại. Đáng chú ý, trên Contract B (`sql`, không được train), adapter không những không gây regression mà còn tăng `pass^3` từ `0.15` lên `0.32` vì quá trình SFT kỷ luật hoá đầu ra ngắn gọn giúp tỷ lệ tuân thủ đúng khối ```` ```sql ```` tăng từ `0.67` lên `0.99`.

## 4 · Export (cùng 30 dev task đầu của Contract A, k = 3)
| file | MB | pass^1 | pass^k | format |
|---|---|---|---|---|
| trước export (HF, cùng 30 task) | — | 1.00 | 1.00 | 1.00 |
| `n21-f16.gguf` | 1198.2 | 1.00 | 1.00 | 1.00 |
| `n21-Q8_0.gguf` | 639.4 | 1.00 | 1.00 | 1.00 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.94 | 0.93 (0.9333) | 1.00 |

Các file GGUF đều đóng gói sẵn bản chat template riêng bên trong metadata (`template_in_gguf = true`, `4,168` ký tự) và được `llama-server --jinja` áp dụng trực tiếp. Khi gửi đúng `enable_thinking=false`, cả bản `f16` và bản lượng tử hoá 8-bit `Q8_0` (nhỏ hơn `47%`) **không mất bất kỳ điểm nào** (`pass^3 = 1.00`), trong khi bản 4-bit `Q4_K_M` (nhỏ hơn `67%`) giữ nguyên `100%` định dạng tool-call JSON và chỉ giảm nhẹ `pass^3` xuống `0.93` (`28/30` task đạt 3/3 lượt) do sai số lượng tử hoá trên model 0.6B nhỏ.

## 5 · Điều chúng tôi chưa chắc
Phép đo hiện tại vẫn có các giới hạn: (1) Tập dev gồm `60` task cho mỗi contract (và `30` task ở bước export GGUF) từ thế giới giả lập LogiX-VN với 6 họ tác vụ cố định nên biên sai số lấy mẫu cho mỗi task vào khoảng `±1.67%` (CP3) và `±3.33%` (CP4); (2) Mỗi cấu hình chỉ train với **một seed duy nhất** (`seed = 21`) và chấm ở `k = 3` lượt (`temperature = 0.7`), nên chưa ước lượng được phương sai giữa các lần khởi tạo LoRA khác nhau; (3) Trên GPU 4 GB VRAM, phép chiếu `lm_head` chỉ tính trên các vị trí token mang loss (`labels != -100`, kiểm chứng chênh lệch loss `0.0` tuyệt đối so với hàm gốc) và bước GGUF serve trên CPU (`b12977`), nên tốc độ wall-clock sẽ khác với Colab T4.

---

## 6 · Thí nghiệm mở rộng (Bonus, +10 điểm — dữ liệu chi tiết tại `results/bonus_*.json`)

### Bonus A (+2đ) · Export / Serve với `--no-template-kwargs` (không gửi `enable_thinking=false`)
Chạy lại chính file `n21-Q8_0.gguf` trên cùng 30 dev task (`k = 3`) nhưng bỏ `chat_template_kwargs` (`results/bonus-export-Q8_0-no-template-kwargs.json`):

| Cấu hình serve `n21-Q8_0.gguf` | pass^1 | pass^3 | format | prompt tok/call | tokens / solved |
|---|---|---|---|---|---|
| Mặc định (`enable_thinking=false`) | 1.00 | **1.00** | 1.00 | 1033 | 2986 |
| `--no-template-kwargs` (mặc định template Qwen3) | 0.38 | **0.27** (0.2667) | 0.92 | 948 | 4812 |

**Giải thích:** Chat template lưu trong GGUF của Qwen3 mặc định bật chế độ suy nghĩ (`<|im_start|>assistant\n<think>\n` để mở) khi không nhận cờ `enable_thinking=false`. Điều này gây ra hai lỗi đồng thời: (1) **Lệch prefix** so với lúc train (model được học sinh `<tool_call>` ngay sau khối đóng sẵn `<think>\n\n</think>\n\n`), khiến 12 lượt vi phạm Luật 1 (`update_status` trước `get_shipment`); và (2) **Cạn ngân sách `max_tokens = 160`** ngay bên trong khối `<think>…</think>` chưa kịp đóng, làm `42/90` lượt kết thúc rỗng (`"không có câu trả lời cuối"`). Thí nghiệm này chứng minh cùng một file GGUF hoàn hảo vẫn sập từ `1.00` xuống `0.27` nếu cấu hình render chat template lúc serve lệch khỏi lúc train.

### Bonus B (+3đ) · `--target q_proj,v_proj` vs `all-linear` ở số tham số tương đương (~10.0M params)
Để so sánh công bằng theo ngân sách tham số, ta nâng rank của `q_proj,v_proj` lên **`r = 70, α = 140`** (`10,035,200` tham số = `1.66%`, giữ nguyên tỷ lệ `α/r = 2.0`, khớp `99.43%` với `10,092,544` tham số của `all-linear r = 16, α = 32`), train `15.4` phút và chấm trên cùng 60 dev task (`results/bonus-qv-r70-*.json`):

| Cấu hình LoRA | Tham số train | Train loss | Tool `zero` pass^1 | Tool `zero` pass^3 | Tool tok/solved | SQL `few` pass^3 |
|---|---|---|---|---|---|---|
| `all-linear` (`r=16, α=32`) | 10,092,544 (1.67%) | 0.0639 | 0.98 | **0.97** (58/60) | 3445 | 0.32 |
| `q_proj,v_proj` (`r=70, α=140`) | 10,035,200 (1.66%) | 0.0589 | 0.99 | **0.98** (59/60) | 3415 | 0.32 |

**Đối chiếu với *"LoRA Without Regret"* (Thinking Machines Lab, 2025):** Bài báo chỉ ra rằng khi lượng thông tin cần học lớn hoặc đòi hỏi nạp tri thức miền mới vào các tầng MLP (`gate_proj`, `up_proj`, `down_proj`), `all-linear` vượt trội hơn hẳn chỉ gắn LoRA vào attention dù tăng rank `r` cho bằng số tham số. Tuy nhiên, trên tập Contract A nhỏ (`34,400` supervised tokens, nhỏ hơn gần `300×` so với ngân sách `10M` tham số) mà bản chất tác vụ là **định tuyến thông tin đã nằm sẵn trong context/tool response sang cú pháp JSON** (vốn do cơ chế attention đảm nhiệm chính), cả hai cấu hình đều chạm trần hiệu năng (`58/60` vs `59/60`, chênh đúng 1 task trong nhiễu lấy mẫu `k=3`) và cho cùng điểm regression SQL (`0.32`).

### Bonus C (+5đ) · Train cả hai contract (`--contracts tool sql`) và bài đo Regression thay thế
Huấn luyện gộp `--contracts tool sql` (`adapters/n21-lora-both`, `1,407` dòng, `3.76%` token mang loss, `23.0` phút) và chấm trên 60 dev task mỗi contract (`results/bonus-both-*.json`):

| Model / Adapter | Tool `zero` pass^3 (tok/solved) | SQL `zero` pass^3 (format · tok/solved) | SQL `few` pass^3 (format · tok/solved) |
|---|---|---|---|
| Base `Qwen3-0.6B` | 0.08 (14468) | — | 0.15 (0.67 · 1971) |
| LoRA chỉ `tool` (`n21-lora`) | **0.97** (3445) | — | 0.32 (0.99 · 1255) |
| LoRA cả `tool + sql` (`n21-lora-both`) | **0.95** (3463) | **0.83** (1.00 · **318**) | 0.68 (1.00 · 630) |

Model đa nhiệm `tool + sql` giữ vững `pass^3 = 0.95` trên `tool` đồng thời đưa `sql (zero-shot)` lên **`pass^3 = 0.83`** (`pass^1 = 0.91`, `format = 1.00`) chỉ với **`318` tok/solved** (cao hơn cả `sql few-shot` `0.68` vì model được train ở prompt `zero-shot`).
**Khi đã train cả hai contract thì đo regression bằng gì?** Khi cả `tool` lẫn `sql` đều nằm trong tập huấn luyện, không còn contract nội bộ nào của LogiX đại diện cho kỹ năng *chưa được train*. Lúc đó, regression check bắt buộc phải chuyển sang **một benchmark độc lập ngoài miền LogiX** để kiểm tra hiện tượng quên thảm khốc (catastrophic forgetting) trên năng lực tuân thủ chỉ dẫn tổng quát của model gốc. Thực nghiệm trực tiếp trên tập held-out **trích xuất tin nhắn đặt hàng tiếng Việt sang JSON** (`56` mẫu dev tách theo group từ `examples/free/make_orders.py`, `k = 3`, zero-shot, `results/bonus-*-ext-orders-zero.json`) cho kết quả: `base` đạt `pass^1 = 0.15, pass^3 = 0.07` → `n21-lora-both` đạt **`pass^1 = 0.18, pass^3 = 0.11` (`Δ pass^3 = +0.0357`)**, xác nhận việc train đồng thời cả hai contract không làm suy giảm kỹ năng trích xuất JSON tiếng Việt ngoài miền.
