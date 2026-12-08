# LAB 22 · Báo cáo serving Trợ lý Vận hành

Nhóm: **TQN** · Thành viên: **Trần Quang Nam** · MSSV: **2A202603516**. Ngày đo: 08/12/2026. Máy Lenovo 83LY, Intel Core i7-14650HX, RAM 15,73 GiB, NVIDIA GeForce RTX 5060 Laptop GPU 8 GB; Windows, Python 3.13.17. Engine: llama.cpp 1.1.1-dev, build 12977 (1579b0254), CUDA 12.4. Model Qwen3-0.6B: bản smoke được đề cho phép, không phải 8B.

## Khuyến nghị

Trong phạm vi thí nghiệm này, dùng **Qwen3-0.6B-Q8_0**, llama-server CUDA, `-np 1`, đặt phần system và tool cố định đầu prompt. Q8 qua cả hai cửa đã đo; Q4 trượt. Ở SLO đã chọn, bộ đo báo knee **6.0 req/s**, tại đó TTFT p95 1,222 s, ITL p50 6,27 ms và goodput 4,112 req/s. Đây là ước lượng ngắn hạn, chưa chứng minh hệ thống duy trì được tải 6 req/s: chỉ hoàn tất 4,112 req/s và phép kiểm ổn định của starter cho phép thời gian xả hàng đợi dựa trên độ dài request. Cần chạy dài hơn trước khi dùng làm công suất vận hành. Ở mức 4 req/s goodput là 3,700 req/s và p95 0,553 s.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot | 1 | `results/sweep.json` |
| Knee theo starter | 6.0 req/s | `results/sweep.json` |
| SLO ghi trước | TTFT p95 ≤ 2 s; ITL trung bình mỗi request ≤ 100 ms | `submission/PREDICTIONS.md` |

## 1 · KV calculator

Với attention GQA thông thường: bytes/token = 2 (K,V) × số layer × số KV head × head dimension × 2 byte F16. Qwen3-0.6B và 1.7B: 114.688 B/token; 4B và 8B: 147.456 B/token; 14B: 163.840 B/token. Không áp dụng công thức này cho hybrid hoặc MLA. Đối chiếu Qwen3-0.6B ở `-c 4096`: F16 tính 448,00 MiB, server báo 448,00 MiB; Q8_0 tính và báo 238,00 MiB; cả hai lệch 0%. Q8_0 tính cả scale 2 byte cho mỗi block 32 phần tử.

## 2 · Thứ tự prompt

Dự đoán đã ghi trước trong `submission/PREDICTIONS.md`: A nhanh hơn B; reuse 256 khó cứu B vì thời gian đổi ở đầu. Đo 20 lượt/biến thể, `-np 1`, model Q4:

| Biến thể | TTFT trung vị | cache_n trung vị | prompt_n trung vị |
|---|---:|---:|---:|
| A, reuse 0 | 17 ms | 2.990 | 42,5 |
| B, reuse 0 | 596 ms | 14 | 3.018,5 |
| B, reuse 256 | 409 ms | 14 | 3.018,5 |

Kết quả phù hợp dự đoán về cache: reuse 256 không khôi phục được khối cố định sau token thời gian thay đổi; chênh lệch TTFT B giữa hai lượt đo không chứng minh reuse đó có hiệu quả vì cache_n không đổi. Thử cắt lịch sử cho cache_n 3 với reuse 0 và 3.002 với reuse 256; lượt đầu của trim demo mất gần 50 giây, nhưng không có số đo để xác định nguyên nhân, nên không dùng TTFT lượt ấy để so sánh hiệu năng. Dự đoán ghi trước chỉ nêu A nhanh hơn B, chưa dự đoán cụ thể chênh lệch bao nhiêu lần như câu hỏi trong guide.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Gate ghi lúc 16:26 trước khi đo: mean KLD ≤ 0,05, same-top ≥ 90%, điểm VN giảm tối đa 5 điểm phần trăm so với BF16. Lý do: ưu tiên giữ phân phối và chất lượng tác vụ; một câu trong 30 tương ứng 3,33 điểm phần trăm. Base logits BF16 dùng cùng văn bản, 8 chunk × 512 token. `llama-bench` pp512 và tg128 lặp 3 lần (mean ± stddev).

| Bản | GiB | Decode t/s | Prefill t/s | Mean KLD | Same-top | PPL ratio | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,37 | 343,8 ± 26,8 | 17.128 ± 869 | 0,057356 | 85,49% | 1,03958 | 17 | Trượt |
| Qwen3-0.6B-Q8_0 | 0,60 | 274,9 ± 13,4 | 18.785 ± 5.044 | 0,001478 | 97,451% | 0,999078 | 22 | Qua |
| Qwen3-0.6B-BF16 | 1,12 | 145,4 ± 2,8 | 5.013 ± 931 | ≈0 | 100% | 0,999999 | 21 | Qua |

Q4 trượt cả cửa phân phối lẫn cửa VN (giảm 13,33 điểm). Q8 nhanh hơn BF16 khoảng 89% ở decode, Q4 nhanh hơn Q8 khoảng 25% nhưng không đạt gate. Trên lần đo CUDA này prefill của hai quant cũng cao hơn BF16 rất rõ; không khẳng định quant chỉ tăng tốc decode trên máy này. Độ lệch prefill Q8 lớn và có thể phụ thuộc kernel, thiết bị và trạng thái máy. Q8 hơn BF16 một câu là sai khác nhỏ trên 30 câu, không chứng minh chất lượng thực tế cao hơn.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop với khoảng đến ngẫu nhiên dạng Poisson được chuẩn hóa về rate, seed 22 chung, 20 request/mức, prefix chung, warm-up hai lượt mọi slot, output 32 token `ignore_eos`, `-c = 4096 × np`. Dự đoán trước: hai slot tốt hơn một. Kết quả ngược dự đoán; `-np 1` tốt nhất trong lượt này.

| -np | Rate → TTFT p95 (giây) | Knee starter (req/s) | ITL p50 ở rate 1 (ms) |
|---:|---|---:|---:|
| 1 | 1→0,220; 1,5→0,326; 2→0,317; 3→0,379; 4→0,553; 6→1,222; 8→1,825* | 6,0 | 5,88 |
| 2 | 1→0,351; 1,5→1,109; 2→8,431*; 3→9,435* | 1,5 | 7,58 |
| 4 | 1→0,295; 1,5→0,627; 2→2,005; 3→2,527*; 4→17,062* | 1,5 | 8,80 |

Dấu *: starter đánh dấu hàng chờ đang tăng. Knee là mức cao nhất trước điểm đầu vi phạm TTFT, có lỗi hoặc bị đánh dấu không ổn định; các mức knee đều có ITL p95 của trung bình theo request dưới 100 ms. ITL p50 tại tải 1 tăng từ 5,88 lên 7,58 và 8,80 ms khi tăng slot. Lượt thăm dò ban đầu được giữ trong `results/sweep-exploratory.json`, có ít mức tải ở np 2/4; lượt bảng trên dùng dải tải thấp hơn sau thăm dò, không phải lần xác nhận độc lập. Các cờ cụ thể lưu trong `argv` của từng đường.

![Knee](../results/sweep.svg)

## Giới hạn

Model 0,6B nhỏ hơn 8B của đề, 30 câu tổng hợp không kiểm chứng toàn bộ nghiệp vụ hay tool calling; chưa đo cửa 2 context dài nên không đủ cơ sở đưa vào production. Chỉ 20 request/mức và một seed: p95 là quan sát thứ 19, rất nhạy với nhiễu; máy có ứng dụng khác đang dùng GPU, độ trễ np 2/4 biến động mạnh. Đánh giá ổn định của starter là heuristic cho lượt ngắn, không phải chứng minh steady state: đo dài hơn, nhiều seed và theo dõi hàng đợi, tốc độ hoàn tất trước khi chọn công suất. Tốc độ tính trên chính cấu hình này, không áp dụng trực tiếp cho máy khác hoặc 8B. Base logits `.kld`, model và log nằm cục bộ và được gitignore; để người khác tái lập cần cấp model/base hoặc tạo lại theo lệnh dưới đây. Không có số liệu thực nghiệm cho 8B.

Tái lập trong PowerShell sau khi có model và bản CUDA b12977: đặt `$env:PYTHONUTF8='1'`, `$env:LLAMA_BIN_DIR` tới thư mục binary; chạy `python steps/1_kv.py --model models/Qwen3-0.6B-Q4_K_M.gguf --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0`, `python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf --trim-demo`, `python steps/3_quant.py --models models/Qwen3-0.6B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-BF16.gguf --base-model models/Qwen3-0.6B-BF16.gguf --repeats 3`, rồi `python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --rates 1 1.5 2 3 4 6 8 --n 20 --slo-ttft 2 --slo-itl 0.1 --stop-factor 10`. Đo lại có thể cho kết quả khác; giữ nguyên gate và dự đoán trước khi đo.
