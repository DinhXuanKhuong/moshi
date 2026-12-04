# Chạy baseline Moshiko trên AudioMC

Benchmark dùng checkpoint gốc `kyutai/moshiko-pytorch-bf16` và split test của AudioMC, gồm 452 hội thoại và 1.712 rubric. Chạy batch 1 trên một GPU CUDA. Có hai bước độc lập: sinh câu trả lời bằng Moshiko và chấm phần text đã lưu để tính APR/ARS.

## Môi trường và dữ liệu

Trên server, checkout riêng đã có ở `/media/volume/RealtimeSpeechLM/moshi-audiomc`. Cập nhật bằng `git pull --ff-only`. Nếu chưa có checkout, clone từ GitHub:

```bash
cd /media/volume/RealtimeSpeechLM
git clone --single-branch --branch codex/moshi-audiomc-prefix-tuning \
    https://github.com/DinhXuanKhuong/moshi.git moshi-audiomc
```

Script mặc định dùng `moshi/.venv/bin/python` trên volume và import mã Moshi từ checkout benchmark. Inference cần PyTorch có CUDA, các dependency của Moshi, `scipy`, `soundfile`, `pyarrow` và `protobuf` để đọc vị trí token của SentencePiece. Trên Debian/Ubuntu, TTS cần `libespeak-ng1` và `espeak-ng-data`. Môi trường trên A100 đã có các gói này. Bước chấm dùng thêm package Python `openai`.

| Thành phần | Mặc định dưới `/media/volume/RealtimeSpeechLM` | Biến ghi đè |
| --- | --- | --- |
| Dataset | `datasets/audiomc/90ea11040fd05f41cf433b90f97ada45d847c500/data/test-00000-of-00001.parquet` | `AUDIOMC_PARQUET` |
| Model, Mimi và tokenizer | `moshiko-trace/checkpoints/` | `AUDIOMC_CHECKPOINTS` |
| Python inference | `moshi/.venv/bin/python` | `AUDIOMC_PYTHON` |
| Python và model chấm | Cùng Python, `gpt-6-luna` | `AUDIOMC_JUDGE_PYTHON`, `AUDIOMC_JUDGE_MODEL` |

## Chạy và theo dõi tiến độ

Nếu cần thoát SSH trong khi chạy, gõ `tmux new -s audiomc` trước khi chạy lệnh. Nhấn Ctrl+B rồi D để rời phiên. Dùng `tmux attach -t audiomc` để quay lại.

```bash
cd /media/volume/RealtimeSpeechLM/moshi-audiomc
git pull --ff-only
run=/media/volume/RealtimeSpeechLM/runs/moshiko-audiomc-e0
bash scripts/run_audiomc.sh generate "$run"
```

`tqdm` hiển thị bước tính checksum checkpoint, sau đó là số hội thoại hoàn tất và thời gian còn lại ước tính. Có thể mở terminal thứ hai để theo dõi:

```bash
tail -f /media/volume/RealtimeSpeechLM/runs/moshiko-audiomc-e0/progress.log
```

Khi generation hoàn tất, chạy judge **trong terminal đã export API key**. Nếu vào phiên mới, nhập lại key bằng lệnh dưới đây; có thể bỏ qua ba dòng đầu nếu biến đã có. Judge thực hiện một yêu cầu API cho mỗi rubric có câu trả lời cần chấm, cộng các lần thử lại khi gặp lỗi.

```bash
read -rsp 'OpenAI API key: ' OPENAI_API_KEY
echo
export OPENAI_API_KEY
bash scripts/run_audiomc.sh judge "$run"
```

Có thể dùng `bash scripts/run_audiomc.sh all "$run"` để chạy hai bước liên tiếp. `all` kiểm tra API key và khả năng import package trước khi chạy GPU. API sẽ kiểm tra quyền truy cập model và hạn mức ở lần gọi judge đầu tiên.

Judge mặc định là `gpt-6-luna`. Nếu lần trước gặp HTTP 404 với `o4-mini` và chưa lưu verdict nào, có thể chạy lại ngay trong cùng thư mục. Khi đã có verdict, dùng cùng model để chấm tiếp. Báo tên judge cùng APR/ARS và giữ cùng judge khi so sánh các checkpoint. [Thông tin model và giá](https://developers.openai.com/api/docs/models/gpt-6-luna).

### Chấm rubric bằng OpenAI Batch API

Khi `responses.jsonl` đã có đầy đủ 452 câu trả lời, chạy trên nhánh `codex/moshi-prefix-tuning` trong terminal đã export `OPENAI_API_KEY`:

```bash
cd /media/volume/RealtimeSpeechLM/moshi-prefix-tuning
run=/media/volume/RealtimeSpeechLM/runs/moshiko-audiomc-b8
bash scripts/run_audiomc.sh judge-batch "$run"
```

Lần đầu gửi job và in Batch ID. Chạy lại **cùng lệnh** để xem trạng thái và số rubric đã chấm, hoặc tải kết quả khi job hoàn tất. Có thể đóng SSH trong lúc chờ. Job chạy trên OpenAI với cửa sổ 24 giờ và mức giá Batch. Mỗi request vẫn có đúng một rubric và dùng cùng prompt với `judge`. Các câu trả lời rỗng được xử lý cục bộ. [OpenAI Batch API](https://developers.openai.com/api/docs/guides/batch).

Xem `$run/judge-batch/scores.json` và `$run/judge-batch/verdicts.jsonl` khi đủ kết quả. Nếu batch hết hạn hoặc có rubric lỗi, script giữ những kết quả đã nhận và ghi file lỗi để kiểm tra. Sau đó có thể dùng `bash scripts/run_audiomc.sh judge-batch "$run" --retry-failed` để chỉ gửi rubric còn thiếu. Điểm tổng chỉ được xuất khi đã có đủ verdict.

Để thử Batch API với một hội thoại đã sinh, dùng `judge-batch-one RUN_DIR ID` rồi lặp lại lệnh để lấy kết quả. Kết quả thử nằm trong `RUN_DIR/judge-batch/api-smoke/ID/`.

Nếu gián đoạn, chạy lại cùng lệnh với cùng thư mục. Generation dùng lại các hội thoại đã ghi đủ JSON và WAV. Judge tiếp tục từ hội thoại đã chấm xong gần nhất. Manifest đối chiếu checksum, cấu hình và commit. Khi chạy tiếp, giữ checkout ở commit đã chạy trước đó. Nếu muốn đổi cấu hình, dùng thư mục run mới. Script khóa thư mục để hai tiến trình không ghi cùng lúc.

Để kiểm tra nhanh một vài hội thoại, dùng thư mục khác với lần chạy đầy đủ:

```bash
bash scripts/run_audiomc.sh generate \
    /media/volume/RealtimeSpeechLM/runs/moshiko-audiomc-smoke \
    --limit 3 --verify-replay
```

Có thể thay `--limit` bằng một hoặc nhiều tham số `--conversation-id ID` để chọn case. `--verify-replay` kiểm tra mọi frame lịch sử trả về khớp token text và audio đã khóa. Số liệu smoke chỉ dùng để kiểm chứng pipeline.

### Thử API judge trên một hội thoại

Server đã có kết quả sinh audio và text cho hội thoại `plrw2n71ditatq03`. Trong phiên đã export `OPENAI_API_KEY`, chạy lệnh sau để chấm các rubric của hội thoại này mà không chạy lại GPU:

```bash
cd /media/volume/RealtimeSpeechLM/moshi-audiomc
bash scripts/run_audiomc.sh judge-one \
    /media/volume/RealtimeSpeechLM/runs/moshiko-audiomc-smoke-6fa429b \
    plrw2n71ditatq03
```

Hoặc dùng `generate RUN_DIR --conversation-id ID` trước để sinh một mẫu mới. AudioMC chấm một hội thoại có rubric, vì vậy một file WAV tùy ý chưa đủ để chạy judge. Bước `judge-one` cần câu trả lời text không rỗng và ghi kết quả vào `RUN_DIR/api-smoke/ID/`. Nếu chạy lại cùng lệnh sau khi chấm xong, script đọc verdict đã lưu. Trong `verdicts.jsonl`, trường `judge_model` xác nhận model trả về từ API.

### Kiểm chứng trước khi chạy đầy đủ

Đã kiểm tra schema và số lượng của toàn bộ test split. Trên A100, hai hội thoại AudioMC chạy qua launcher với `--verify-replay`, gồm trường hợp khuyết transcript assistant. Cả hai ghi WAV và số đo, trong đó một hội thoại phát ra câu trả lời và một hội thoại im lặng đến hết cửa sổ sinh. Một câu hỏi tổng hợp ngắn, cùng seed, cho cùng text, số frame và biên độ đỉnh giữa đường gọi `LMGen` chuẩn và đường benchmark khi tắt replay. Bật replay với một lịch sử ngắn vẫn sinh được audio và text. Đã thử bước chấm bằng API giả lập, gồm kiểm tra APR/ARS, phản hồi sai định dạng và chạy tiếp từ verdict đã lưu. Lần gọi judge thật dùng API key của phiên SSH chạy benchmark.

## Giao thức inference và chấm

1. Giữ bản ghi người dùng, gồm cả khoảng ngừng và phần tự sửa. Resample sang mono 24 kHz để nạp Mimi. Mỗi frame tương ứng 80 ms.
2. Dùng eSpeak NG en-us ở 155 từ/phút để đọc phần transcript của assistant trong lịch sử. Căn token SentencePiece theo mốc bắt đầu từ của bộ tổng hợp và dùng PAD/EPAD theo các khoảng ngắt. Chèn 240 ms im lặng giữa các lượt trong lịch sử. Nếu transcript assistant bị khuyết, giữ thứ tự các lượt user và bỏ qua phần assistant trống, theo cách dựng lịch sử của Scale. Dataset hiện có một trường hợp như vậy.
3. Replay lịch sử trong một session streaming, ép cả token text và audio của assistant. Tại ranh giới lượt user cuối, giữ những token của lịch sử còn trễ theo từng codebook và để các token của lượt mới được sinh tự do. Dùng sampling mặc định của Moshiko với seed cố định theo hội thoại. Sau lượt user cuối có tối đa khoảng 30 giây im lặng. Nếu đã có phản hồi và đã phát hết audio user, dừng khi 1,2 giây liên tục không có lời đáp. Ngưỡng RMS phát hiện lời là 0,01, với yêu cầu hai frame liền nhau vượt ngưỡng để xác nhận thời điểm bắt đầu.
4. Chấm Inner Monologue của câu trả lời cuối, kèm lịch sử transcript, từng rubric một. Prompt đang dùng là bản diễn đạt lại prompt của Scale. Câu trả lời text rỗng nhận điểm 0 cho các rubric. Lỗi API hoặc lỗi định dạng làm dừng bước chấm để có thể chạy tiếp. APR là tỷ lệ hội thoại đạt tất cả rubric. ARS lấy trung bình trong từng hội thoại trước rồi lấy trung bình giữa các hội thoại.

Scale nạp lịch sử assistant dưới dạng text. Pipeline này nạp cả text và audio tổng hợp do Moshiko dùng các luồng song song. Khi so sánh với Prefix Tuning, giữ chung dữ liệu, cách dựng lịch sử, sampling và judge. Để đánh giá chất lượng nghe, ngắt lời và backchannel, cần một bài đánh giá bổ sung trên audio thực tế.

## Đọc và lưu kết quả

### Thử batch inference

Trên nhánh `codex/moshi-prefix-tuning`, thêm `--batch-size` vào lệnh `generate`. Dùng thư mục mới cho mỗi cấu hình. Ví dụ thử batch 8 với 16 hội thoại, rồi thay 8 bằng 12 hoặc 16 nếu còn đủ VRAM. Nếu gặp OOM, giảm xuống 4.

```bash
cd /media/volume/RealtimeSpeechLM/moshi-prefix-tuning
volume=/media/volume/RealtimeSpeechLM
bash scripts/run_audiomc.sh generate "$volume/runs/audiomc-probe-b8" \
    --batch-size 8 --limit 16 --verify-replay
```

Trong batch, các hội thoại có độ dài gần nhau được xử lý cùng nhóm. Replay và điểm dừng vẫn tính theo từng hội thoại. Sampler dùng các số ngẫu nhiên được seed riêng theo ID/vị trí trong dataset và phép lấy mẫu top-k theo phân phối tích lũy. Do thuật toán lấy mẫu của đường batch 1 khác, cùng seed không đảm bảo câu trả lời giống hệt. Để so sánh điểm giữa checkpoint gốc và adapter, chạy cả hai với cùng chế độ và batch size. Để so sánh tốc độ giữa các batch size, dùng cùng nhóm hội thoại và cùng tùy chọn kiểm chứng.

Xem `batch_inference.audio_seconds_per_second`, `conversations_per_minute`, `active_frame_fraction` và peak VRAM trong `performance.json`. Thời gian batch gồm mã hóa lịch sử, inference và gom đầu ra của các hội thoại, chưa tính render eSpeak và ghi file. Dùng batch 1 để đo thời gian xử lý từng frame và RTF của đường mặc định.

Thử trên A100 40 GB với checkpoint Moshiko gốc, cùng 16 hội thoại ngắn và `--verify-replay`:

| Batch size tối đa | Giây audio xử lý mỗi giây | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | ---: | ---: | ---: |
| 8 | 12,25 | 26,70 | 27,06 |
| 16 | 17,33 | 38,60 | 38,93 |

Cả hai lần thử đều vượt qua kiểm tra replay trên tất cả frame lịch sử. Batch 16 nhanh hơn khoảng 42% trong lần thử này nhưng gần chạm VRAM của GPU. Khởi đầu **batch 8 khi chạy toàn tập**. Kết quả trên nhóm chọn theo thời lượng ngắn chưa xác lập giới hạn VRAM của các hội thoại dài.

| File | Nội dung |
| --- | --- |
| `progress.log` | Tiến độ và lỗi của lần chạy. |
| `generation_manifest.json`, `judge_manifest.json` | Git commit, fingerprint đầu vào, cấu hình inference, model chấm và fingerprint prompt. |
| `conversations/*.json`, `conversations/*.wav`, `responses.jsonl` | Kết quả theo hội thoại, gồm audio và text để kiểm tra hoặc chấm lại. |
| `performance.json` | p50/p95 thời gian xử lý frame ở lượt cuối, RTF, độ trễ đến tiếng nói đầu tiên tính từ khi user dứt lời, số lần trả lời sớm hoặc im lặng, số lần chạm giới hạn sinh, và peak VRAM. Độ trễ phản hồi đo theo timeline replay, chưa gồm đường truyền và thiết bị audio. |
| `verdicts.jsonl`, `scores.json` | Quyết định theo rubric, APR/ARS toàn tập, theo trục, theo độ dài lịch sử và nhóm Audio-Cue khi metadata cung cấp ID. |

Giữ WAV, câu trả lời, verdict chi tiết và log trên volume. Khi báo cáo lên GitHub, commit các JSON tổng hợp và manifest đã rà soát, kèm số hội thoại hoàn tất và commit của harness.

Nguồn: [Giao thức AudioMC](https://arxiv.org/html/2512.14865v1#S3), [hướng dẫn chấm của Scale](https://huggingface.co/datasets/ScaleAI/audiomc#evals), [callback của eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/master/src/include/espeak-ng/speak_lib.h).
