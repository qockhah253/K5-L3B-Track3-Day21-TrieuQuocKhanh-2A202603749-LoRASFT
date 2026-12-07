# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở chế độ `decision`, chỉ đúng 37/1194 token (3.1%) ở quyết định cuối `<tool_call>…</tool_call><|im_end|>` được tính loss, còn toàn bộ phần trước đó (system prompt chứa 5 quy tắc + JSON schema của 6 tool, câu hỏi của user, các lượt gọi tool trước, mọi khối `<tool_response>`, và cả đoạn mở đầu lượt cuối `<|im_start|>assistant\n<think>\n\n</think>\n\n`) đều bị gán nhãn `-100` để chỉ đóng vai trò ngữ cảnh. Các khối `<tool_response>` tuyệt đối không được mang loss vì đây là kết quả truy vấn từ thế giới bên ngoài (SQLite runtime) chứ không phải văn bản model được phép sinh; nếu tính loss lên chúng, model sẽ học thói quen tự bịa observation giả thay vì phát `<|im_end|>` để dừng lại chờ hệ thống chạy tool thật. Việc tách mỗi quyết định thành một dòng riêng (`decision` thay vì `all-assistant` với 106 token) cũng rất quan trọng trên Qwen3 vì chat template chỉ chèn khối rỗng `<think>\n\n</think>\n\n` ở lượt assistant cuối cùng (`1/4` lượt khớp prefix khi render nguyên trajectory), nhờ đó prompt lúc inference (`add_generation_prompt=True`) mới là prefix khớp tuyệt đối với chuỗi lúc train. Ngược lại, nếu dùng `--mode everything` (1194/1194 = 100% token mang loss), gần 97% gradient sẽ bị lãng phí vào việc học thuộc lòng system prompt/schema tĩnh và bắt chước cả lời user lẫn `<tool_response>`, làm loãng tín hiệu học quyết định gọi tool và khiến loss giảm ảo mà chất lượng thực thi tác vụ lại suy giảm.
