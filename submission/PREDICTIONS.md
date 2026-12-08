# Dự đoán và điều kiện trước khi đo

Ngày 08/12/2026. Dự đoán: A có TTFT thấp hơn B nhờ tiền tố cố định được cache; reuse 256 khó giúp B vì token thời gian đổi ở đầu. Với GPU laptop, dự đoán 2 slot cho knee cao hơn 1 slot; thêm đến 4 có thể làm ITL tăng. SLO cố định trước: TTFT p95 ≤ 2 giây, ITL trung bình mỗi request ≤ 100 ms. Gate xem submission/gate.json. Dùng Qwen3-0.6B để tự tạo base logits BF16 vì project không có base logits 8B của giảng viên; kết quả không đại diện 8B.
