# Prefix Tuning cho suy luận hội thoại giọng nói của Moshiko

**Trạng thái:** Thiết kế kỹ thuật, ngày 04/12/2026. Chưa chạy benchmark hoặc huấn luyện.

Lệnh chạy baseline, giao thức replay đã triển khai, cách theo dõi và đọc kết quả được mô tả trong [hướng dẫn chạy AudioMC](audiomc-baseline-run.md).

**Câu hỏi nghiên cứu:** Với checkpoint [`kyutai/moshiko-pytorch-bf16`](https://huggingface.co/kyutai/moshiko-pytorch-bf16) được đóng băng, prefix K/V học được ở Temporal Transformer có cải thiện khả năng dùng ngữ cảnh trong hội thoại tiếng Anh nhiều lượt, trong khi vẫn giữ được tốc độ và hành vi hội thoại của Moshiko không?

Giả thuyết chính là can thiệp vào Temporal Transformer có thể giúp mô hình áp dụng thông tin đã nghe và duy trì chỉ dẫn. Voice Editing còn phụ thuộc vào việc nhận biết tín hiệu tự sửa trong âm thanh, và Audio-Cue Memory còn phụ thuộc vào codec và khả năng nhận biết tín hiệu phi ngôn ngữ. Phân tích các nhóm này riêng. Kết quả trên AudioMC hỗ trợ kết luận về hội thoại nhiều lượt bằng giọng nói. Phạm vi suy luận tổng quát hoặc chuyển sang tiếng Việt cần đánh giá riêng.

Li & Liang tối ưu biểu diễn liên tục mà attention có thể đọc ở nhiều tầng. Lester và cộng sự học embedding mềm tại đầu chuỗi. Dùng **Prefix Tuning theo tầng** làm phương pháp chính và **Prompt Tuning ở đầu vào** làm đối chứng về vị trí can thiệp. Hai paper kiểm chứng ý tưởng trên mô hình văn bản. Khả năng chuyển sang Moshi là giả thuyết cần kiểm tra. [Prefix-Tuning](https://arxiv.org/abs/2101.00190), [Prompt Tuning](https://arxiv.org/abs/2104.08691).

## 1. Benchmark checkpoint gốc trên AudioMC

### Giao thức phát lại

AudioMC có 452 hội thoại tiếng Anh, 1.712 tiêu chí nhị phân và một split `test`. Giao thức gốc cung cấp toàn bộ lịch sử, giữ audio gốc của user, nạp các lượt assistant trước dưới dạng text rồi chấm **duy nhất câu trả lời assistant ở lượt cuối**. Nếu cho mô hình tự trả lời các lượt trước, câu hỏi ghi âm sẵn có thể mất tiền đề, đặc biệt ở Self Coherence. [Dataset card](https://huggingface.co/datasets/ScaleAI/audiomc), [paper §3 và phụ lục A.4](https://arxiv.org/html/2512.14865v1#S3).

**Giao thức chính của dự án: AudioMC với lịch sử cố định được render cho Moshi.** API streaming hiện nhận mã Mimi của user. Dùng replay có teacher forcing cho lịch sử assistant để hai checkpoint được điều kiện hóa bằng cùng nội dung. Cách render này khác đầu vào text trực tiếp trong giao thức của Scale, nên ghi rõ tên giao thức trên mọi bảng điểm và so sánh checkpoint trong cùng harness.

1. Khóa revision của AudioMC. Chuẩn hóa tên và giá trị null theo schema thực tế, dựng các lượt theo số thứ tự, xác định lượt user cuối từ audio và kiểm tra transcript tương ứng. Parse `rubric` thành danh sách tiêu chí và giữ một ID hội thoại ổn định. Kiểm tra tính đầy đủ của 452 hội thoại và 1.712 tiêu chí trước khi chấm.
2. Giữ nguyên user audio, gồm khoảng ngừng trong câu, nhiễu nền và lời tự sửa. Chuyển sang mono 24 kHz và chia frame 1.920 mẫu theo Mimi. Với các lượt assistant lịch sử, render transcript bằng một TTS được khóa phiên bản, giọng và cấu hình, căn thời gian từ với đúng tokenizer/padding của Moshiko, rồi mã hóa audio bằng Mimi. Cache chung một timeline hai kênh cho mọi phương pháp. Ghi rõ quy tắc khoảng ngừng giữa lượt và phần lịch sử audio được tổng hợp.
3. Tạo một streaming session cho mỗi hội thoại. Phát lịch sử đã căn chỉnh với assistant text và audio được ép vào đúng stream, đồng thời nạp user audio trên kênh user. Điểm móc là [`LMGen._step`](../../moshi/moshi/models/lm.py#L669): `depformer_replace_tokens` hiện chỉ thay audio. Cần thêm đường ép text trước cả Depformer và lần ghi token text vào ring buffer. Đổi token bằng logic theo **frame đã áp dụng delay**, đối chiếu với đường dựng chuỗi của [`LMModel.forward`](../../moshi/moshi/models/lm.py#L322), và kiểm tra các frame vượt ranh giới giữa replay và generation. Giữ KV cache và offset qua mọi lượt. Reset trạng thái LM và Mimi giữa các hội thoại.
4. Chuyển sang sinh tự do khi bắt đầu lượt user cuối. Giữ nguyên user audio của lượt này rồi cấp im lặng đã encode cho phần còn lại. Chốt trên dữ liệu ngoài AudioMC quy tắc lấy phần trả lời cuối, thời lượng chờ tối đa, khoảng im lặng để kết thúc và phần đuôi để xả delay. Giữ phần trả lời thực sự bắt đầu trong lúc user còn nói và log riêng hiện tượng backchannel hoặc overlap. Lưu audio và text đã căn chỉnh. Chấm text Inner Monologue của cùng lần sinh audio; đối chiếu với transcript của đầu ra nghe được trên một mẫu kiểm tra chọn trước.
5. Đo tổng số frame của lịch sử đã render. Mặc định của Moshiko là cửa sổ attention 3.000 frame, khoảng 240 giây ở 12,5 Hz. Đây là giới hạn truy cập trực tiếp trong attention của mỗi lớp, không phải điểm cắt toàn bộ tín hiệu lịch sử trong hidden state. Phát hết lịch sử với rolling cache gốc, giữ các case dài trong kết quả chung và báo thêm nhóm theo thời lượng thực tế. [Paper Moshi §3.2–3.4](https://arxiv.org/html/2410.00037v2), [cấu hình checkpoint trong loader](../../moshi/moshi/models/loaders.py#L90).

Replay nhiều lượt với assistant tự sinh có thể dùng làm phép thử phụ cho hành vi streaming. Tách kết quả này khỏi điểm fixed-context vì nội dung lịch sử có thể đổi giữa các phương pháp. Dùng bộ kiểm tra hội thoại độc lập nếu muốn đưa ra kết luận về xử lý ngắt lời, backchannel và overlap.

### Metrics chấm câu trả lời cuối

Gọi `r[i,j]` là kết quả 0/1 của tiêu chí `j` trong hội thoại `i`. Mỗi hội thoại có trọng số ngang nhau.

| Metric | Tính và diễn giải |
| --- | --- |
| **Overall APR** (chính) | Trung bình `all_j(r[i,j])` qua các hội thoại. Chỉ đạt khi tất cả tiêu chí của hội thoại đạt. |
| **Overall ARS** (phụ) | Trung bình `mean_j(r[i,j])` qua các hội thoại. Bắt được tiến bộ từng phần, kể cả khi APR thấp. |
| **APR và ARS theo trục** | Inference Memory, Instruction Retention, Self Coherence và Voice Editing. Báo riêng Audio-Cue Gated trong Inference Memory nếu có thể xác định ID từ metadata hoặc nguồn chính thức. |
| **Chênh lệch so với baseline** | `ΔAPR` và `ΔARS` theo điểm phần trăm. Dùng paired bootstrap 95% trên ID hội thoại cho cả vector rubric, ví dụ 10.000 lần lấy mẫu với seed cố định. Báo `n` và độ bất định ở từng lát dữ liệu. |
| **Chỉ số chẩn đoán** | Tỷ lệ không trả lời, tỷ lệ chạm giới hạn sinh, độ dài phản hồi, điểm theo độ dài lịch sử và bất đồng giữa transcript audio với Inner Monologue. |

Dùng prompt chấm từ dataset card, chấm từng tiêu chí với hội thoại dạng transcript và câu trả lời sinh ở vị trí cuối. Khóa phiên bản judge, prompt và tham số, ưu tiên `o4-mini` như Scale nếu truy cập được. Nếu dùng judge khác, chấm lại mọi phương pháp bằng cùng judge và ghi rõ sự khác biệt. Kiểm tra một mẫu có phân tầng bằng người chấm mù tên phương pháp. Tách lỗi hạ tầng hoặc phản hồi judge sai định dạng khỏi hội thoại có đầu ra rỗng hợp lệ: retry lỗi hạ tầng theo chính sách cố định, báo thiếu coverage nếu chưa xử lý được, và cho đầu ra rỗng điểm 0 theo quy tắc của dự án. [Paper AudioMC §3.3 và A.4](https://arxiv.org/html/2512.14865v1), [giao thức chấm của dataset card](https://huggingface.co/datasets/ScaleAI/audiomc#evals).

### Metrics bảo toàn hội thoại và chi phí

- **Tốc độ**: p50/p95 thời gian xử lý mỗi frame (`Mimi encode → LMGen → Mimi decode`), real-time factor (`thời gian xử lý / thời lượng audio`) ở batch 1, và p50/p95 độ trễ đến âm thanh phản hồi đầu tiên tính từ hết lượt user theo VAD cố định. Giữ riêng phản hồi đến sớm khi user còn nói. Đo trên cùng GPU, có warmup và đồng bộ CUDA khi lấy số đo; thời gian thiết lập session báo riêng. Ngân sách tại tốc độ Mimi là 80 ms/frame; có thể đăng ký trước ngưỡng pilot là p95 tăng tối đa 10% so với Moshiko gốc và RTF dưới 1.
- **Hành vi và độ nghe rõ**: chấm mù một tập nhỏ có overlap, lời ngắt, backchannel và lượt đơn giản. Báo tỷ lệ nói chen không phù hợp và phản hồi đúng lúc. Dùng đối chiếu transcript hoặc WER trên tập có đích phù hợp như phép kiểm tra khả năng nghe rõ, cùng nhận xét của người nghe. APR/ARS đo nội dung; các phép đo này theo dõi chất lượng đầu ra nghe được.
- **Chi phí**: số tham số trainable, kích thước adapter, peak VRAM allocated/reserved lúc train và inference, thời gian train và chi phí tính toán theo số frame. Báo cùng cấu hình GPU, precision và độ dài chuỗi.

## 2. Prefix Tuning trên Temporal Transformer

### Vị trí can thiệp

Moshi khởi tạo Temporal Transformer từ Helium rồi tiếp tục huấn luyện nó như một mô hình đa luồng. Điểm can thiệp là `LMModel.transformer.layers[*].self_attn` của Moshiko đã huấn luyện. [`LMModel.forward_text`](../../moshi/moshi/models/lm.py#L379) tổng hợp embedding text và audio, chạy Temporal Transformer, xuất text logits và đưa hidden state vào Depformer. Cả train lẫn streaming đi qua phần này. Đóng băng toàn bộ tham số pretrained, gồm Temporal Transformer, embeddings, head text, Mimi và Depformer. Depformer vẫn dùng hidden state mới ở inference, vì vậy chất lượng audio phải được đo dù trọng số của nó đóng băng. [Paper Moshi §3.2 và §4.4](https://arxiv.org/html/2410.00037v2).

### Thiết kế KV prefix ban đầu

- Thêm `Kp` và `Vp` học trực tiếp cho từng lớp được chọn, mỗi tensor `[H_kv, P, D_head]`. Khởi tạo K quanh thang giá trị của projected keys và V nhỏ với seed cố định trên dữ liệu train/dev. Khởi điểm `P=16` ở tám lớp cuối, kiểm tra `P=8/32` khi pilot ổn định. Theo cấu hình gốc `H_kv=32`, `D_head=128`, pilot có `2 × 8 × 16 × 32 × 128 = 1.048.576` tham số, khoảng 2 MiB cho trọng số BF16. Ghi số đo theo config thực tế. Học trực tiếp là biến thể gọn để pilot. MLP reparameterization theo Li & Liang là ablation nếu quá trình tối ưu thiếu ổn định.
- Trong [`StreamingMultiheadAttention.forward`](../../moshi/moshi/modules/transformer.py#L533), giữ Q/K thực và RoPE như gốc. Sau `_complete_kv` và trước `expand_repeated_kv`, nối prefix K/V theo chiều key, rồi thêm `P` cột được phép attend vào mask; mask của frame thật giữ nguyên. Học K ở không gian sau RoPE, tách khỏi phần vị trí frame. K/V prefix này không ghi vào `RingKVCache`, không làm tăng offset, không trừ chỗ của 3.000 frame thật và không bị eviction khi ring wrap. Giống hệt quy tắc này ở train và streaming. Đây là bộ nhớ tác vụ cố định dùng chung giữa các hội thoại; nó không lưu nội dung đã bị cuốn khỏi cache.
- Bật prefix theo cấu hình đúng tầng temporal self-attention; đường `P=0` chạy nguyên nhánh cũ, không nối tensor hay đổi mask. Prefix bằng 0 nhưng có cột hợp lệ vẫn làm đổi mẫu số softmax, nên dùng prefix bị tắt hoặc bị mask hoàn toàn để kiểm tra parity. Ở inference nạp adapter trước khi mở session, giữ tensor và shape ổn định khi capture CUDA Graph. Đo bộ nhớ tạm và SDPA backend với prefix vì chi phí có thể vượt kích thước riêng của tensor adapter.
- Các điều kiện kỹ thuật trước khi chạy benchmark gồm parity khi tắt prefix (logits và stream token với greedy, trước và sau reset), parity train/streaming trên chuỗi ép ngắn, kiểm tra cache sau wrap, đảm bảo mask causal của frame thật không đổi, phần frame đầu/cuối tuân thủ delay, và xác nhận gradient chỉ tới adapter. Kiểm tra cả trường hợp batch bị reset một phần và CUDA Graph nếu dùng cho đo tốc độ.

### Dữ liệu và mục tiêu huấn luyện

**AudioMC chỉ là test.** Khóa adapter, hyperparameter, thiết lập replay và judge bằng dữ liệu độc lập trước khi đọc điểm test để chỉnh mô hình. Không đưa audio, transcript, câu hỏi cuối, rubric, dữ liệu chuyển thể hay mẫu tạo bằng cách prompt với đề AudioMC vào training. Dùng bản bất biến của checkpoint gốc và mọi hệ thống với cùng revision dataset. Nếu chạy điểm baseline đầy đủ trước, giữ thiết kế chính cố định và ghi nhận mọi thay đổi sau khi xem test là phân tích thăm dò.

1. **Smoke test pipeline:** dùng vài đoạn tự tạo có transcript/timestamp biết trước, sau đó kiểm tra khả năng batch với [DailyTalkContiguous](https://huggingface.co/datasets/kyutai/DailyTalkContiguous) (card ghi CC BY-SA 4.0). Dùng như mẫu stereo/annotation và nguồn kiểm tra hội thoại thông thường nếu quyền sử dụng phù hợp. [Kyutai moshi-finetune](https://github.com/kyutai-labs/moshi-finetune) cung cấp quy ước kênh trái là Moshi và kênh phải là user, manifest JSONL và công cụ annotate.
2. **Pilot reasoning:** tạo một corpus nhỏ tiếng Anh độc lập với nguồn hội thoại mới và đáp án ở lượt cuối có thể kiểm tra từ trạng thái được gán nhãn. Tạo các dạng kết hợp dữ kiện qua hai lượt, giữ ràng buộc đến cuối, nhất quán với cam kết của assistant, và sửa giá trị đã nói. Đổi domain, template, độ dài, người nói/TTS, vị trí dữ kiện và distractor. Có thể lấy [SpokenWOZ](https://spokenwoz.github.io/) train/dev (CC BY-NC 4.0) làm nguồn phụ cho cross-turn slot và state tracking sau khi kiểm tra quyền dùng và định dạng audio. Với mẫu tổng hợp, thêm bản đọc tự nhiên hoặc dữ liệu nói thật độc lập vào dev để đo khoảng cách với audio tự phát. Chia split theo hội thoại, họ template và người nói khi khả thi, dedup giữa các split và kiểm tra thủ công mẫu cấu trúc khó. Giữ mỗi đoạn đủ ngữ cảnh để giải được đáp án.
3. **Batch và loss:** tiền mã hóa hai kênh bằng Mimi và lưu frame-aligned assistant text. Giữ đầy đủ lịch sử ở input dưới teacher forcing. Dùng text CE trên token câu trả lời đích và các frame PAD/EPAD hợp lệ, đồng thời theo dõi và giảm trọng số PAD nếu nó áp đảo. Tính loss chỉ trên vị trí hợp lệ theo mask của model và mask vùng đáp án; tránh đưa NaN từ các vị trí bị bỏ vào CE. Pilot text-only cần đường train bỏ tính logits Depformer nhưng vẫn dùng cùng hàm delay, BOS, `forward_text` và căn chỉ số loss của `LMModel.forward`. Ablation dùng `L = L_text + λ·L_audio`, với `L_audio` trên các codebook đầu ra của assistant. Nếu dùng nhánh audio, cho gradient đi qua Depformer đóng băng về prefix. So sánh lại timing và khả năng nghe rõ sau cả hai cách train.
4. **Một A100 40 GB:** chạy BF16, freeze backbone (`requires_grad=False`) nhưng giữ autograd trên đường dẫn từ loss về adapter. Tiền mã hóa trước để có thể đưa Mimi ra khỏi GPU khi train. Bắt đầu với microbatch 1 và 128–256 frame phù hợp cho smoke. Dùng gradient accumulation và activation checkpointing khi cần. Tăng độ dài lên 512 rồi 1.024 frame theo profiler, giữ ngữ cảnh có liên quan đến đáp án và báo phân bố độ dài train so với test. Một điểm đầu cho AdamW với prefix trực tiếp là LR `1e-3`, có thể thử thêm `3e-4` và `3e-3` trên dev. Ghi peak VRAM và thời gian thực tế trước khi cam kết chạy dài. Trainable weights ít giúp giảm bộ nhớ optimizer; activations và bộ nhớ attention vẫn cần đo.

### Đối chứng và cách kết luận

| Nhóm | Can thiệp |
| --- | --- |
| E0 | Moshiko BF16 gốc, prefix tắt. |
| E1 | Soft Prompt Tuning, prepend embedding tại đầu vào Temporal Transformer. Xử lý prefill riêng, bỏ hidden/logits của prompt trước khi đưa vào các stream; kiểm tra offset và eviction. Báo rõ prompt chiếm cache hay được pin thành K/V sau prefill, vì tuổi thọ prompt ảnh hưởng phép so sánh với E2. |
| E2 | Prefix Tuning K/V ở tám lớp cuối, `P=16` làm cấu hình pilot. |
| E3 | LoRA trên projection attention trong cùng tập lớp. Fused QKV rank 8 có khoảng 1,05M tham số cho tám lớp với cấu hình gốc, gần E2. Kiểm tra số thực tế và dùng Kyutai LoRA làm tham chiếu triển khai. |
| E2-control | Prefix khởi tạo ngẫu nhiên được giữ cố định, cùng vị trí và số slot với E2. Dùng để kiểm tra ảnh hưởng của việc thêm slot attention. |

Dùng cùng dữ liệu, số frame thấy trong train, loss, lịch sử replay, chính sách sampling và judge cho nhóm chính. Chọn hyperparameter từng phương pháp trên dev với ngân sách tìm kiếm tương đương, báo số tham số thực tế và chạy nhiều seed huấn luyện nếu ngân sách cho phép. Kết luận E2 cải thiện khi ΔAPR có độ bất định đủ nhỏ để hỗ trợ cải thiện và tỷ lệ trả lời, chất lượng hội thoại, tốc độ đạt ngưỡng đã đăng ký. Nếu chỉ ARS tăng, báo tiến bộ từng tiêu chí. Thêm lát chẩn đoán theo trục và theo thời lượng để phân biệt cải thiện dùng ngữ cảnh với phản hồi dài hơn hoặc ít bị cắt hơn.

## 3. Thứ tự triển khai và đầu ra

1. **Harness và baseline:** kiểm tra môi trường A100 qua SSH khi chạy, khóa revision model/dataset và chuẩn hóa input. Dùng hội thoại ngoài AudioMC để xác minh replay, codec, delay và judge. Đóng băng protocol, chạy E0 trên 452 hội thoại và lưu điểm/rubric, lỗi và số đo hiệu năng.
2. **Prefix MVP:** triển khai tiêm K/V riêng cho PyTorch temporal attention, hoàn thành các kiểm tra parity rồi chạy vòng huấn luyện và đánh giá dev nhỏ. Đo VRAM trước khi tăng độ dài chuỗi.
3. **So sánh:** khóa cấu hình và checkpoint từ dev, chạy E1/E2/E3 và đối chứng ngẫu nhiên trên cùng manifest test. Tạo bảng APR/ARS, chênh lệch và khoảng tin cậy, kèm số đo VRAM/tốc độ, kiểm tra đầu ra nghe được và ví dụ lỗi đã được phép báo cáo.

Mỗi run lưu Git SHA, revision checkpoint/tokenizer/codec/dataset, hash manifest, RNG seeds, tham số decoder/stop, TTS và alignment, môi trường GPU/PyTorch, phiên bản judge và cấu hình adapter. Kết quả theo hội thoại lưu ID, số frame replay, trạng thái, đường dẫn artifact, độ dài output và verdict theo rubric để chấm lại mà không chạy lại inference. Lưu audio, checkpoint và log chạy trên volume nghiên cứu. Git giữ code, tài liệu và cấu hình không chứa thông tin đăng nhập.
