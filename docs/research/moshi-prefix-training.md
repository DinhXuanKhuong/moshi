# Huấn luyện K/V Prefix cho Moshiko

Nhánh này triển khai E2 trong [thiết kế nghiên cứu](moshi-audiomc-prefix-tuning.md). Mặc định học 16 vị trí K/V ở tám lớp cuối của Temporal Transformer trong Moshiko BF16, khoảng 1,05 triệu tham số học được. K/V học ở không gian sau RoPE và được nối vào attention sau khi đọc cache của các frame thật. Chúng không chiếm slot của rolling cache. Loại adapter này hoạt động với cùng các lớp attention ở train và streaming inference. Moshiko, Mimi và Depformer dùng trọng số gốc; optimizer chỉ cập nhật K/V prefix.

## Chuẩn bị train và validation

Dùng hai tập hội thoại tiếng Anh độc lập. Tách theo hội thoại, người nói và mẫu kịch bản khi có thể. AudioMC dùng cho đánh giá test. Pipeline không tự thu thập dữ liệu hoặc suy ra timestamp từ transcript. Mỗi hàng JSONL cần đường dẫn WAV stereo 24 kHz tương đối với manifest (kênh trái assistant, kênh phải user), timestamp theo giây cho các từ của assistant trong toàn bộ clip, và khoảng trả lời cần tính loss:

```json
{"id":"train-001","source":"independent-corpus","audio":"audio/train-001.wav","assistant_words":[{"start":0.80,"text":"Sure."},{"start":4.32,"text":"Paris."}],"response_start":4.20,"response_end":5.10}
```

Giữ dữ kiện cần thiết trong clip. Mọi từ đã bị cắt khỏi clip cần được loại khỏi danh sách, và timestamp phải tính lại từ đầu clip. Chuẩn bị riêng hai split. Ví dụ chạy với CPU để tránh tranh GPU trong lúc chạy baseline:

```bash
volume=/media/volume/RealtimeSpeechLM
for split in train val; do
  bash scripts/run_moshi_prefix.sh prepare \
    --device cpu \
    --input "$volume/prefix-data/$split.jsonl" \
    --output "$volume/prefix-data/tokens-$split" \
    --max-frames 512
done
```

Có thể dùng `--device cuda` khi GPU trống để tăng tốc mã hóa Mimi. Mỗi mẫu được lưu dưới dạng safetensors với `codes[17, frames]` (text assistant, 8 codebook assistant, 8 codebook user) và `response_mask[frames]`. Chỉ bước chuẩn bị dữ liệu chạy Mimi. Train đọc token đã cache. Có thể nạp dữ liệu đã tokenize nếu manifest JSONL chứa các trường `id`, `path`, `frames` và mỗi file chứa đúng các tensor trên.

## Huấn luyện trên A100 40 GB

Chạy trong checkout của nhánh `codex/moshi-prefix-tuning`. Wrapper mặc định dùng môi trường Python và checkpoint trên volume. Có thể đổi bằng `MOSHI_PREFIX_PYTHON` và `MOSHI_PREFIX_CHECKPOINTS`.

```bash
volume=/media/volume/RealtimeSpeechLM
run="$volume/runs/moshiko-prefix-e2"
mkdir -p "$run"

bash scripts/run_moshi_prefix.sh train \
  --train "$volume/prefix-data/tokens-train/manifest.jsonl" \
  --val "$volume/prefix-data/tokens-val/manifest.jsonl" \
  --output "$run" \
  --prefix-length 16 --last-layers 8 \
  --batch-size 2 --batch-frames 512 --max-frames 512 \
  --grad-accum 8 --workers 2 \
  --lr 1e-3 --epochs 3 \
  2>&1 | tee -a "$run/train.log"
```

| Tham số | Tác dụng |
| --- | --- |
| `--prefix-length`, `--last-layers`, `--layers 24 25 ...` | Chỉnh số slot và lớp temporal. Nếu truyền `--layers`, các chỉ số lớp bắt đầu từ 0. |
| `--batch-size`, `--batch-frames` | Trần số hội thoại và tổng số frame sau padding của mỗi microbatch. Ví dụ trần 512 frame chỉ chứa được một mẫu dài 512 frame. `--batch-frames 0` bỏ trần frame. |
| `--bucket-width`, `--max-frames` | Độ rộng nhóm theo chiều dài để giảm padding, và độ dài tối đa chấp nhận cho từng mẫu. |
| `--grad-accum`, `--workers` | Số microbatch trên một optimizer step và số worker nạp token. Gradient được chuẩn hóa theo tổng trọng số target trong nhóm tích lũy. |
| `--dtype`, `--no-activation-checkpointing`, `--no-fused-adamw` | Điều chỉnh precision và đánh đổi VRAM so với tốc độ. Mặc định backbone BF16, tham số prefix FP32, activation checkpointing và fused AdamW trên CUDA. |
| `--padding-weight`, `--audio-loss-weight` | Điều chỉnh trọng số PAD/EPAD và loss audio. Bắt đầu với audio weight bằng 0. Nếu muốn ablation có audio, thử `--audio-loss-weight 0.2` trên run riêng. |
| `--lr`, `--weight-decay`, `--grad-clip`, `--key-std`, `--value-std`, `--seed` | Điều chỉnh optimizer, khởi tạo K/V và tính tái lập. |

Để chọn cấu hình GPU, giữ nguyên dữ liệu và số frame tối đa mỗi mẫu. Chạy một epoch ngắn với batch size 1 hoặc cấu hình trên, rồi tăng `--batch-frames` lên 768 hay 1.024 cùng với `--batch-size 2` hoặc 4. So sánh `frames_per_second`, `frame_utilization` và peak CUDA allocated/reserved trong `metrics.jsonl`. Nếu còn dư VRAM, thử bỏ activation checkpointing và đo lại. Khi chạm OOM, giảm trần microbatch hoặc độ dài tối đa trước, sau đó tăng gradient accumulation nếu cần giữ lượng dữ liệu trên mỗi optimizer step. Các giá trị này là điểm khởi đầu; chưa đo throughput của lần huấn luyện Moshiko 7B trên A100.

### Đọc peak CUDA memory

Trainer in một dòng `CUDA peak` ngay sau train và sau validation. Trong `metrics.jsonl`, xem `train.peak_cuda_allocated_gib`, `train.peak_cuda_reserved_gib` và hai trường tương ứng dưới `val`. Các trường cùng tên ở cấp epoch là giá trị lớn nhất của hai giai đoạn.

`Allocated` là bộ nhớ tensor PyTorch đang sử dụng ở thời điểm đỉnh. `Reserved` là bộ nhớ cao nhất mà allocator của PyTorch giữ, gồm cả vùng đệm còn giữ lại. Trainer reset bộ đếm mỗi giai đoạn, nên phép đo vẫn tính trọng số và vùng nhớ đã có lúc bắt đầu. Validation có thể kế thừa vùng nhớ đã reserve từ train. Số liệu này đo tiến trình PyTorch, còn `nvidia-smi` có thể báo số khác do CUDA runtime và tiến trình khác. Nếu gặp OOM, `train.log` ghi peak đã quan sát được trước lỗi; giá trị này không gồm phần cấp phát thất bại.

Text loss chỉ tính tại frame mục tiêu, dùng alignment và delay/BOS của Moshiko. Với audio loss, Depformer chạy trên các frame có ít nhất một codebook cần chấm, vẫn truyền gradient về prefix. Loss validation chọn `best.safetensors`. `last.safetensors` là adapter của epoch gần nhất. `training_state.pt` giúp tiếp tục tại ranh giới epoch bằng cùng lệnh với `--resume`. Có thể tăng `--epochs` khi resume; các tham số khác và manifest phải trùng.

## Đánh giá adapter

Dùng thư mục khác với baseline. Giữ cùng model gốc, AudioMC revision, quy tắc replay và judge:

```bash
volume=/media/volume/RealtimeSpeechLM
run="$volume/runs/moshiko-audiomc-e2"
bash scripts/run_audiomc.sh generate "$run" \
  --prefix-adapter "$volume/runs/moshiko-prefix-e2/best.safetensors"

# Chạy trong terminal đã export OPENAI_API_KEY.
AUDIOMC_JUDGE_MODEL=gpt-6-luna bash scripts/run_audiomc.sh judge "$run"
```

Loader kiểm tra SHA-256 của checkpoint gốc trước khi nạp adapter. Manifest benchmark ghi checksum adapter. Đường inference gốc dùng cấu hình cũ khi không truyền adapter.
