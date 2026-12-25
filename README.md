# AdPO — tái lập không chính thức

Tái hiện lại **AdPO: Enhancing the Adversarial Robustness of Large Vision-Language Models with Preference Optimization** (Liu et al., ICLR 2026, arXiv:2504.01735). Tác giả chưa công bố code. Mọi chi tiết ở đây lấy từ bản arXiv v1 và bản ICLR 2026 (gồm Appendix A–B). Những chỗ paper không nói rõ đều được ghi là *ASSUMPTION* trong code và liệt kê trong `REPRODUCTION_NOTES.md`.

## Ý tưởng được cài đặt

Mỗi bước train, với một batch ảnh sạch `x` (ImageNet, không dùng nhãn):

1. `x_adv` = PGD 10 bước, ℓ∞, ε ∈ {2, 4}/255. Mục tiêu là tối đa hoá ‖φ(x_adv) − φ_org(x)‖², giống attack của FARE (Eq. 4).
2. LVLM proxy (TinyLLaVA: CLIP ViT-L/14 + OpenELM-450M-Instruct) dùng encoder hiện tại để tự sinh câu trả lời:
   - `y_w` trên ảnh sạch,
   - `y_l` trên ảnh nhiễu,
   - cùng một prompt, chọn từ 18 template ở Appendix B.
3. `L_P` là DPO giữa (y_w | x) và (y_l | x_adv) với β = 0.1 (Eq. 5). Reference là LVLM với encoder gốc đóng băng.
4. `L_A` = −log π(y_w | x_adv), chỉ tính trên token câu trả lời (Eq. 6).
5. `loss = L_P + λ·L_A` với λ = 1. Chỉ cập nhật vision encoder.

Encoder sau khi train được xuất sang định dạng open_clip `ViT-L-14`. Đây đúng là định dạng mà code đánh giá của FARE (RobustVLM) nạp cho LLaVA-1.5 và OpenFlamingo, nên có thể đánh giá theo đúng giao thức của paper.

## Cấu trúc

```
adpo/
  prompts.py   18 prompt template (Appendix B)
  encoders.py  hàm feature cho attack (proj_cls mặc định = như FARE; pooled; patch)
  attack.py    PGD port từ FARE (momentum 0.9, khởi tạo ngẫu nhiên, step 1/255)
  losses.py    DPO / IPO (L_P) và NLL trên ảnh nhiễu (L_A)
  lvlm.py      adapter cho TinyLLaVA Factory: sinh câu trả lời on-policy, tính log-prob,
               hoán đổi vision tower policy <-> reference
  train.py     vòng lặp train (torchrun đa GPU, tích luỹ gradient tới batch 128)
  convert.py   HF CLIPVisionModel -> open_clip ViT-L-14 visual state dict
  resume.py    dừng và chạy tiếp giữa các job Slurm
  data.py      ImageNet không nhãn, tiền xử lý như FARE (224, bicubic, center crop)
scripts/
  build_tinyllava_vitl.sh   Bước 0: train LVLM proxy CLIP-L/14 + OpenELM-450M
  train_adpo.sh             train AdPO^2 / AdPO^4 với cấu hình của paper
  eval_llava_robustvlm.sh   đánh giá trên LLaVA-1.5-7B bằng RobustVLM
  slurm/                    cài đặt, config và sbatch cho từng bước
  smoke_real.py             kiểm tra trên GPU với checkpoint thật
  collect_results.py        gom kết quả, so với Table 1
tests/                      unit test trên CPU với mô hình nhỏ khởi tạo ngẫu nhiên
```

## Chạy trên cụm Slurm

Sửa đường dẫn một lần trong `scripts/slurm/config.sh` (ImageNet, COCO, Flickr30k, VQAv2, TextVQA, dữ liệu LLaVA). Repo và mọi output phải nằm dưới `/media/<user>` hoặc `/media02/<user>`.

```bash
# Login node, một lần
bash scripts/slurm/setup_env.sh      # 2 môi trường: train (TinyLLaVA) và eval (RobustVLM)
bash scripts/slurm/fetch_assets.sh   # tải model và checkpoint FARE
nohup bash scripts/slurm/fetch_eval_data.sh > fetch_eval_data.log 2>&1 &   # dữ liệu đánh giá, khoảng 33 GB
nohup bash scripts/slurm/fetch_llava_data.sh > fetch_llava_data.log 2>&1 & # dữ liệu train proxy, thêm khoảng 48 GB
huggingface-cli login                # ImageNet: chấp nhận điều khoản ở huggingface.co/datasets/timm/imagenet-1k-wds trước

# Từng bước, xem kết quả bước trước rồi mới chạy bước sau
bash scripts/slurm/submit.sh check         # 0. liệt kê dữ liệu/model còn thiếu, không nộp job
bash scripts/slurm/submit.sh calib         # 1. CLIP và FARE² có sẵn: phải ra gần Table 1
bash scripts/slurm/submit.sh proxy         # 2. train TinyLLaVA ViT-L/14
bash scripts/slurm/submit.sh imagenet      #    ImageNet train ở 224 px, job CPU (~43 GB); cần cho bước 3 trở đi
bash scripts/slurm/submit.sh smoke         # 3. kiểm tra trên GPU với proxy thật, đo VRAM và thời gian
bash scripts/slurm/submit.sh pilot         # 4. 50k ảnh, ε = 2, L_A kiểu DFT, tự đánh giá ("dft aio": thêm bản chỉ AIO; "sft": NLL thường)
bash scripts/slurm/submit.sh full          # 5. AdPO đầy đủ ở ε = 2 như bản ICLR (full sft = L_A kiểu arXiv v1)

bash scripts/slurm/rescore.sh             # lấy lại điểm COCO/Flickr của job đánh giá lỗi ở SPICE (bản cũ)
python scripts/collect_results.py          # bảng kết quả đặt cạnh số của paper
```

- Xem trước lệnh mà không nộp job: thêm `DRY=1`.
- Đổi tài nguyên: `SBATCH_OPTS="--gres=gpu:1 --cpus-per-task=6"`. Đổi partition: `SBATCH_PARTITION=...`. Số GPU phải là 1, 2, 4 hoặc 8.
- **Giới hạn của cụm:** 2 GPU và 12 CPU mỗi job, 2 job GPU chạy cùng lúc, 48 giờ, quota `/media02` 160 GiB. Job vượt giới hạn bị hủy tự động.
- **Resume:** trước giờ hết hạn 15 phút, job train tự lưu `resume.pt`, dừng và requeue. Nếu job lỗi, nộp lại đúng lệnh cũ để chạy tiếp. Không đổi số GPU hay cấu hình giữa chừng; trainer sẽ báo lỗi nếu bị đổi.

Không dùng Slurm thì gọi trực tiếp `scripts/build_tinyllava_vitl.sh`, `scripts/train_adpo.sh`, `scripts/eval_llava_robustvlm.sh`. Unit test: `python -m pytest -q tests`.

`log.jsonl` ghi lại `L_P`, `L_A`, `reward_acc`, `reward_margin`, độ dài câu trả lời, độ tương đồng cosine của feature, và các chỉ số kiểm tra giả thuyết "cặp preference suy biến" (ReAdPO T0, xem `adpo/diagnostics.py`):

| Chỉ số | Ý nghĩa |
|---|---|
| `frac_identical_pairs`, `prefix_frac`, `tok_f1` | y_w trùng hệt y_l; tỉ lệ phần đầu câu trùng nhau; F1 theo token |
| `sigma_neg_u`, `pio_coef` | σ(−u) và hệ số β·σ(−u) mà PIO đặt lên g(y_w, x) − g(y_l, x_adv) |
| `p_min_adv`, `p_mean_adv`, `frac_tok_p_lt_0.1` | xác suất token của y_w trên ảnh nhiễu |
| `conflict_tok_frac` | tỉ lệ token (thuộc phần đầu trùng) có λ·w_t < β·σ(−u): PIO thắng AIO, đẩy ngược chiều robust |

- `probe.jsonl`: mỗi `--diag_every` bước (mặc định 100, và trước bước 1), trên 8 ảnh cố định, từng mẫu một. Gồm ρ = ⟨g_adv, g_cl⟩/‖g_adv‖², ‖g_cl‖, ‖g_adv‖, cos(d_P, d_A), ‖d_P‖/(λ‖d_A‖), u, p_min.
- `pairs.jsonl`: vài cặp (y_w, y_l) đã giải mã ở mỗi bước log, để đo độ tương đồng ngữ nghĩa offline.
- Các chẩn đoán không làm đổi kết quả train (có test kiểm tra trọng số trùng từng bit).

## Con số tham chiếu (Table 1 bản ICLR 2026, LLaVA-1.5-7B; clean / 2/255 / 4/255)

Dùng để kiểm tra luồng chạy đúng, không cần trùng từng số. Bản ICLR chỉ train một mô hình AdPO ở ε = 2/255 và đánh giá ở cả hai mức ε.

| Encoder | COCO | Flickr30k | TextVQA | VQAv2 |
|---|---|---|---|---|
| FARE² | 109.9 / 53.6 / 31.0 | 71.1 / 29.5 / 17.5 | 31.9 / 14.7 / 9.1 | 71.7 / 34.9 / 23.0 |
| AdPO | 115.3 / 68.9 / 47.6 | 75.9 / 38.6 / 27.9 | 35.5 / 24.2 / 17.6 | 73.6 / 52.3 / 37.6 |

Số FARE² trong paper trùng với số công bố trong repo RobustVLM, nên dùng checkpoint có sẵn của tác giả FARE (bước `calib`) để kiểm tra khâu đánh giá, không cần train lại.
