# Chạy baseline Moshiko trên AudioMC test

Dùng một bản clone riêng và môi trường Python của Moshi trên server. Trên Ubuntu/Debian, cần thư viện hệ thống `libespeak-ng1` và dữ liệu giọng `espeak-ng-data`. Cài `scipy`, `soundfile`, `pyarrow` và `protobuf` vào Python chạy inference nếu thiếu. SentencePiece dùng protobuf để lấy vị trí ký tự của từng token. Python chạy judge cần thêm `openai` và có thể cấu hình riêng qua `AUDIOMC_JUDGE_PYTHON`.

```bash
git clone --branch codex/moshi-audiomc-prefix-tuning \
    https://github.com/DinhXuanKhuong/moshi.git moshi-audiomc
cd moshi-audiomc
volume=/media/volume/RealtimeSpeechLM
bash scripts/run_audiomc.sh generate "$volume/runs/moshiko-audiomc-smoke" --limit 1
bash scripts/run_audiomc.sh generate "$volume/runs/moshiko-audiomc-e0"
bash scripts/run_audiomc.sh judge "$volume/runs/moshiko-audiomc-e0"
```

Chạy bước judge trong terminal đã export `OPENAI_API_KEY`. Có thể dùng `all` để chạy hai bước liên tiếp. Thư mục smoke cần khác thư mục chạy đầy đủ. Script hiển thị tiến độ bằng tqdm, ghi `progress.log`, và dùng lại các hội thoại đã lưu khi lặp lại lệnh với cùng đầu vào. Mặc định dùng revision AudioMC `90ea11040fd05f41cf433b90f97ada45d847c500` và checkpoint gốc trong volume. Dùng `AUDIOMC_PARQUET`, `AUDIOMC_CHECKPOINTS` hoặc `AUDIOMC_PYTHON` để đổi đường dẫn.

Giữ PCM gốc của user sau khi đổi về 24 kHz mono. Lịch sử assistant được tổng hợp cục bộ với eSpeak NG en-us (155 từ/phút), căn từ theo timestamp của bộ tổng hợp và nạp vào luồng assistant text/audio trước lượt user cuối. Thêm 240 ms khoảng ngừng giữa các lượt lịch sử. Moshiko sinh với thiết lập sampling mặc định từ đầu lượt user cuối, dùng seed cố định theo hội thoại. Phần đuôi có tối đa khoảng 30 giây và dừng sau 1,2 giây im lặng liên tục nếu đã bắt đầu trả lời. Thời gian đến lời đáp dùng ngưỡng năng lượng cố định và vị trí frame của đoạn replay. Đây là độ trễ trên timeline audio của mô phỏng streaming, trình bày cùng p50/p95 thời gian xử lý frame và RTF. Chi phí kết nối và thiết bị âm thanh nằm ngoài phép đo.

`generation_manifest.json` ghi revision và checksum, `performance.json` ghi metrics inference, `scores.json` ghi APR/ARS. Judge dùng văn bản Inner Monologue của lần sinh audio và mặc định gọi `o4-mini-2025-04-16` một lần cho mỗi rubric. Prompt là bản diễn đạt lại hướng dẫn Scale. Điểm thuộc giao thức replay dành cho Moshiko có giọng assistant tổng hợp. Kết quả có thể dùng để so sánh các checkpoint chạy chung giao thức này. Giữ WAV, transcript, verdict và log trên volume. Khi công bố kết quả, đưa các JSON tổng hợp và cấu hình tái lập đã rà soát lên GitHub. Phép chấm nghe mù để đánh giá giọng nói, overlap và backchannel cần người đánh giá và không nằm trong điểm tự động.

Nguồn thiết kế [AudioMC Dataset Card](https://huggingface.co/datasets/ScaleAI/audiomc) và [hướng dẫn eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/master/src/include/espeak-ng/speak_lib.h).
