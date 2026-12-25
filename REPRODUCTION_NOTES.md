# Ghi chú tái lập AdPO

Nguồn: arXiv:2504.01735 v1 và bản ICLR 2026 trên OpenReview (có Appendix A–B, Table 3–4 mới). Không có code chính thức.

## 1. Paper nói rõ (đã cài đúng)

| Mục | Giá trị | Vị trí trong paper |
|---|---|---|
| Dữ liệu train | ImageNet, chỉ dùng ảnh, không dùng nhãn | Sec. 4 |
| Attack khi train | PGD 10 bước, ℓ∞, ε = 2/255 (bản ICLR chỉ train một mô hình; bản arXiv có thêm ε = 4/255) | Sec. 4, Eq. 4 |
| Mục tiêu attack | max ‖φ(x_adv) − φ_org(x)‖²₂, φ được cập nhật trong lúc train | Eq. 4 |
| LVLM proxy | TinyLLaVA = CLIP ViT-L/14 + OpenELM-450M-Instruct | Sec. 3.3, 4 |
| Cặp preference | online: policy tự trả lời trên ảnh sạch (y_w) và ảnh nhiễu (y_l), cùng prompt | Sec. 3.3 |
| Prompt | 18 template | Appendix B |
| L_P | DPO, reference = mô hình gốc, β = 0.1 | Eq. 5 |
| L_A (AIO) | dynamic fine-tuning: −Σ_t sg(π(y_w^t \| x_adv)) · log π(y_w^t \| x_adv), chỉ token câu trả lời (bản arXiv: NLL thường, nay là ablation "SFT" ở Table 12) | ICLR Eq. 7 |
| Tổng | L_P + λ·L_A, λ = 1 | Sec. 3 |
| Tham số train | chỉ vision encoder | Sec. 4 |
| Optimizer | AdamW, lr 1e-5, weight decay 1e-4, 2 epoch, batch 128 | Sec. 4 |
| Đánh giá untargeted | APGD 100 bước với caption ground-truth, dừng sớm theo ngưỡng (CIDEr < 10 cho COCO, < 2 cho Flickr, 0 cho VQA), 500 ảnh | Sec. 4.1, App. A |
| Đánh giá targeted | APGD 10 000 bước, ε = 4/255, 5 chuỗi mục tiêu × 20 ảnh | Sec. 4.2 |

## 2. Paper không nói, nên phải giả định

| Mục | Giả định trong code | Lý do | Cờ để đổi |
|---|---|---|---|
| Feature dùng trong Eq. 4 | CLS đã chiếu (output của open_clip ViT), không chuẩn hoá | giống FARE, mà AdPO mô tả attack "như FARE" | `--attack_feature {proj_cls,pooled,patch}` |
| Step size PGD | 1/255, momentum 0.9, khởi tạo ngẫu nhiên đều | mặc định của FARE | `--pgd_stepsize` |
| Cách sinh câu trả lời | greedy, tối đa 64 token | không được nêu | `--max_new_tokens` |
| Chọn prompt | ngẫu nhiên đều trong 18 template cho mỗi ảnh | không được nêu | `--prompt_mode {random,fixed}` |
| Lịch learning rate | warmup tuyến tính 7% rồi cosine | giống FARE (1400/20000 bước) | `--warmup_frac` |
| L_A | DFT, tổng theo token rồi lấy trung bình batch; chỉ số tổng trong Eq. 7 ghi \|y_l\|, hiểu là \|y_w\| | bám công thức | `--la_kind {dft,sft}`, `--la_reduction {sum,mean}` |
| Độ phân giải | 224 px, như FARE; LLaVA dùng 224 px khi nạp checkpoint open_clip | FARE/RobustVLM làm như vậy | — |
| Checkpoint TinyLLaVA | tự train bằng TinyLLaVA Factory (recipe OpenELM, chỉ đổi vision tower) | checkpoint công khai dùng ViT-B/16 | `scripts/build_tinyllava_vitl.sh` |
| Lưu ImageNet | ảnh đã qua Resize(224, bicubic) + CenterCrop(224), lưu JPEG chất lượng 95, không giảm kênh màu (4:4:4) | giữ quota (~43 GB thay vì 146 GB); hình học khớp torchvision từng pixel; nén lại gây sai lệch trung bình 1,8/255 (PSNR 40 dB, đo trên COCO), nhỏ hơn eps = 2/255 nhưng cùng bậc; lưu không mất dữ liệu cần 90–100 GB, vượt quota | `QUALITY=` khi nộp `imagenet` |
| Giao thức APGD | `ensemble` của RobustVLM (có thể đổi sang `apgd`) | paper viết "100-step APGD, following [85, 86]" | `ATTACK=` |

**Chiều của λ.** Bản arXiv tự mâu thuẫn về việc tăng λ có lợi cho clean hay cho robust. Bản ICLR đã thống nhất: clean gần như không đổi theo λ, λ lớn hơn thì robust hơn, tốt nhất quanh λ = 1.

## 3. Rủi ro tái lập cần biết

1. **Lớp cuối của encoder không được cập nhật.** TinyLLaVA đọc hidden layer −2. Vì vậy L_P và L_A không truyền gradient vào block transformer cuối, `post_layernorm` và projection. Trong khi đó attack `proj_cls` lại đi qua đúng các phần này. Khi đánh giá LLaVA, RobustVLM cắt bỏ block cuối nên không ảnh hưởng. Nhưng OpenFlamingo và zero-shot classification dùng block cuối, mà block này vẫn y nguyên CLIP gốc. Nếu số liệu trên OpenFlamingo lệch nhiều so với Table 1, đây là chỗ đầu tiên cần kiểm tra. Có thể tác giả đã cấu hình khác (ví dụ chọn layer −1), nhưng paper không nói.
2. **LVLM proxy chưa có sẵn.** Chất lượng câu trả lời của TinyLLaVA tự train ảnh hưởng trực tiếp đến y_w và y_l. Nên kiểm tra nhanh mô hình trên một vài benchmark (VQAv2, TextVQA) trước khi chạy AdPO.
3. **Chi phí.** Mỗi bước gồm PGD 10 vòng trên ViT-L (như FARE), cộng 2 lần sinh câu trả lời và 5 lần forward teacher-forced (3 lần có gradient) qua LVLM 0.9B tham số. Chi phí vì vậy cao hơn FARE nhiều lần. Nên chạy pilot với `--max_images` để ước lượng thời gian thực tế.
4. **Đánh giá.** Paper chỉ dùng 500 ảnh cho mỗi task. Phương sai giữa các lần lấy mẫu có thể vài điểm CIDEr, nên cố định seed khi so sánh.

5. **Cán cân hai loss.** Đạo hàm của L_P theo log-prob của một câu không vượt quá β = 0.1 (bằng 0.05 lúc bắt đầu). Với DFT, đạo hàm của L_A theo log-prob của token t là p_t, nên L_A tự bỏ qua các token mà mô hình cho xác suất thấp trên ảnh nhiễu, và tổng trọng số của một câu nằm giữa 0 và T. Eq. 7 viết tổng (`--la_reduction sum`, mặc định); `mean` chia cho độ dài câu. `pilot dft sft` so DFT với NLL thường.
6. **NaN khi sinh theo batch (đã sửa).** Với torch 2.2.2 và bf16, mask mặc định của OpenELM cho NaN ở các câu bị left-padding, và `generate` trả về câu rỗng mà không báo lỗi. `lvlm.py` chọn nhánh mask `sdpa` của OpenELM để tránh. `smoke_real.py` kiểm tra lại trên GPU.

## 4. Những gì đã được kiểm thử

Unit test chạy trên CPU với mô hình nhỏ khởi tạo ngẫu nhiên (`python -m pytest -q tests`, 24 test đều qua):

- Chuyển đổi HF CLIP sang open_clip cho output trùng khớp (sai số dưới 1e-5), và feature `proj_cls` đúng bằng output open_clip mà FARE dùng.
- PGD giữ ‖δ‖∞ ≤ ε và ảnh trong [0, 1], tăng loss so với nhiễu ngẫu nhiên, và không ghi gradient vào tham số mô hình.
- DPO ra đúng log 2 khi policy trùng reference. Hai cách rút gọn của L_A tính đúng. L_A kiểu DFT cho đúng giá trị, gradient bằng −sg(p_t) trên token câu trả lời và 0 ở padding; kiểu SFT trùng NLL cũ. Log-prob từng token cộng lại đúng bằng tổng trả về.
- Log-prob tính theo batch (có padding) bằng log-prob tính từng mẫu. Kết quả sinh với left-padding không phụ thuộc batch.
- Một bước train chỉ cập nhật vision tower của policy. LLM, connector và reference tower giữ nguyên.

- Chạy bị dừng (hoặc bị kill) rồi resume cho trọng số trùng từng bit với chạy liền mạch (CPU, một tiến trình).
- Chẩn đoán (ReAdPO T0): hệ số PIO khớp autograd cho DPO và IPO; tỉ lệ token xung đột đúng trên ví dụ dựng tay (bằng 0 với SFT); probe gradient không đổi RNG, không để lại `.grad`, cho kết quả lặp lại được; bật chẩn đoán cho trọng số trùng từng bit với khi tắt; chế độ chỉ AIO (`--pref_loss none`) chỉ còn L_A.
- Gradient checkpointing có tính lại các lớp LLM và không đổi gradient.

Ngoài unit test, adapter đã chạy với code TinyLLaVA Factory và OpenELM gốc (commit 6c57c26, trọng số ngẫu nhiên, CPU, torch 2.2.2).

**Chưa kiểm thử:** checkpoint TinyLLaVA thật (môi trường build không truy cập được Hugging Face), chạy trên GPU, và các con số thực nghiệm. `fake_tinyllava.py` mô phỏng API `prepare_inputs_labels_for_multimodal` của TinyLLaVA Factory nhưng không phải code gốc. Bước `smoke` kiểm tra các điểm này trên GPU với checkpoint thật. Resume với nhiều GPU cũng chưa được thử.
