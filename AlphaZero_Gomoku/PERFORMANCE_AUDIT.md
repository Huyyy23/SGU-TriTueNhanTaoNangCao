# Performance audit Gomoku

**Trạng thái: audit thăm dò, chưa hoàn tất ma trận yêu cầu.** Kết quả đo bên dưới là số thực nghiệm của lần chạy này; nhận định từ source và giả thuyết được đánh dấu riêng. Không sửa mã nguồn chính, luật hay checkpoint; không huấn luyện. Các phép đo không đủ để kết luận chất lượng tác tử hoặc parity Python/C++.

## 1. Kết luận ưu tiên

| Ưu tiên | Bằng chứng và phạm vi | Hướng điều tra / giới hạn |
|---|---|---|
| P1: kiểm tra nước cấm Renju | **Đo:** cProfile một lượt AZ v0, Renju, bàn trống, Python MCTS + CUDA: `forbidden_moves` tích lũy 2,738/3,278 s = **83,5%** tổng thời gian có profiler; `_open_three_groups` 70,1%, `_open_four_groups` 64,9%. Các tỷ lệ lồng nhau, không cộng lại. | Tập trung `gomoku/rules/renju.py:32-57,195-229,231-252`; benchmark cache, thuật toán và native hóa riêng. Giữ semantics, kiểm thử forbidden/exact-five và parity trước/sau. Tỷ lệ profiler không đại diện mọi bàn. |
| P1: inference AZ trên CPU | **Đo:** Normal bàn trống, Python MCTS, 200 simulations: CPU 9.282,9 ms/nước, CUDA 353,1 ms/nước, trung bình 3 mẫu; cùng checkpoint, seed và board. `predict` chiếm lần lượt 99,1% và 77,6% thời gian đo có instrument. | CPU mặc định 10 intra-op threads; CUDA nhanh hơn khoảng **26,3× trong mẫu này**, không chứng minh mức tăng trên các máy hay trạng thái khác. Kiểm tra thread count và batch trước khi chọn thiết bị. Thứ tự chạy cố định, chưa có CI. |
| P2: một lá mỗi lần inference | **Source:** `players/az_player.py:52-62`, batch 1; `az/model.py:92-104` chuyển tensor sang device và kết quả về CPU. Torch Profiler ghi H→D tổng 4,224 µs và D→H 9,760 µs cho 5 inference, và `cudaStreamSynchronize` self CPU 257,8 µs cho 15 calls. | GPU memcpy event không bao gồm toàn bộ chờ host/scheduling; không cộng các event chồng lấp và không coi chúng là phần trăm một nước. Batching chỉ hợp lý nếu giữ chất lượng và parity; single-game search phụ thuộc tuần tự. |
| P2: GUI và tree | **Source:** `ui/pygame_frontend.py:117-145` tải model hai lần lúc bắt đầu, đồng bộ trong GUI; `:205-229` tính nước trên thread; `:513-515` thêm nhịp 0,8–0,2 s theo speed 1–4. `players/az_player.py:40-50` tạo cây mới mỗi lượt. | Đo riêng startup và giao diện trước khi tối ưu; tái sử dụng cây có thể đổi tìm kiếm và cần quality gate. Không khẳng định có reload model mỗi nước. |
| P3: backend native | **Đo:** cùng Normal bàn trống, CUDA: Python 353,1 ms, C++ 452,7 ms; CPU: Python 9.282,9 ms, C++ 10.305,7 ms. Mỗi ô chỉ 3 mẫu, chạy theo thứ tự cố định. | Không có bằng chứng native nhanh hơn ở workload này; hiệu ứng nhỏ và khác biệt GPU bị nhiễu, không suy rộng. C++ chỉ thay tree; luật, board, inference vẫn Python. |

Giới hạn Amdahl minh họa, **không phải speedup dự kiến**: loại bỏ hoàn toàn thành phần forbidden tích lũy 83,5% trong profile Renju này cho trần xấp xỉ 6,1×; loại bỏ hoàn toàn `predict` 77,6% trong phép Normal CUDA cho trần xấp xỉ 4,5×. Chúng giả định thành phần đo độc lập, không overhead và không đổi workload; không có bằng chứng rằng có thể đạt trần đó.

## 2. Phương pháp, artifacts và giới hạn

- Windows 10.0.22631, Python 3.10.6, PyTorch 2.14.1+cu126, RTX 4060 Laptop, driver 610.88; 16 CPU logic, Torch mặc định 10 intra-op và 10 inter-op threads. GPU dùng chung với desktop.
- Normal checkpoint `checkpoints/normal/az_normal_weights.pt`, SHA-256 `14a898a58ad5fd04c3f6e68467140ad7fce61fc7e4c58842896ac9dc7d5fd6e4`; Renju checkpoint `checkpoints/renju/az_renju_weights.pt`, SHA-256 `42bdd1c941658ef91591224b0156d90ad6eeae0473e30f79eeda849392755870`. So sánh CPU/CUDA sử dụng cùng checkpoint Normal; không dùng kết quả hai luật để so sức chơi.
- `performance-audit-20261203/positions.json`: lịch sử nước đi tái lập, chọn từ các nước hợp lệ, seed 1234 và loại vị trí terminal. Mỗi luật có bàn trống, 12 và 40 plies. **40 plies không chứng minh là cuối trận**: chưa đo endgame thực. Bàn Normal và Renju có thể khác nhau; không dùng chênh lệch giữa chúng để kết luận tác động riêng của luật.
- `performance-audit-20261203/agents_warmed.csv`: 42 tổ hợp 7 agent × 2 luật × 3 vị trí, Python MCTS/patterns, agent cổ điển CPU, AZ CUDA, mỗi ô **chỉ 1 mẫu**; 39 hoàn tất, 3 timeout sau 8 s **tính cả khởi tạo subprocess**, không phải lower bound chính xác của thời gian chọn nước. Mỗi model AZ, kể cả trong wrapper, được warm-up 5 inference. `agents.csv`/`agents.log` là lượt trước đó: wrapper chưa warm-up đúng, không dùng để kết luận về wrapper. Không thể ước lượng P95 hay độ phân tán từ một mẫu. `az` là alias của `az_v1_threat` (`players/factory.py:43-44`), nên không đo hai lần cùng implementation.
- `performance-audit-20261203/benchmark.csv`: Random/Heuristic 5 mẫu; AZ v0 3 mẫu với 200 simulations/mẫu, Python/C++ × CPU/CUDA, Normal bàn trống, cùng seed/checkpoint, 5 inference warm-up. `az_cpu` là nhãn của đối tượng AZPlayer dùng để đo cả CPU **và** CUDA: xem cột `device`. CUDA đồng bộ trước/sau lượt và trước/sau từng `predict`; đo đã instrument có overhead. Model được tạo trước bấm đồng hồ. Giá trị P95 nội suy từ 3–5 mẫu rất không ổn định, chỉ là thống kê mẫu, không phải P95 production. Inference total cộng toàn bộ lần gọi của các mẫu, bao gồm chuyển dữ liệu và đồng bộ.
- `performance-audit-20261203/rules.csv`: 5 mẫu/microbenchmark, `forbidden_cold` tạo rules object mới trước mỗi phép đo, `legal_moves_cached` tái dùng rules object; đối tượng cache có thể đã được làm ấm khi dựng bàn. `board_copy` là phép copy tách rời, không phải đóng góp trong một lượt.
- Profile riêng: `cprofile_normal_early_cuda.txt`, `cprofile_renju_early_cuda.txt`, `torch_profiler_inference.txt`; profile làm thay đổi thời gian. Torch Profiler đo **5 calls batch 1** sau warm-up, không phải toàn bộ 200 simulations. `resources_renju_profile.json` ghi mẫu toàn hệ thống trong lượt Renju đang profile; `agents.log`, `rules.log`, `profiler.log`, `environment.json`, và `performance_audit_run_20261203.log` là log gốc. Không lấy GPU utilization của toàn hệ thống làm utilization riêng tiến trình.
- Chưa có CPU/CUDA matched cho Renju, các vị trí khác, wrapper, hay C++ ở các vị trí khác; chưa đo mỗi core/GPU theo mọi ô, peak RSS theo mỗi lượt, VRAM theo mọi ô, per-stage selection/expansion/evaluation/backprop độc lập, GUI thực tế hoặc phân phối nhiều seed. Không có latency percentiles đáng tin cậy cho ma trận; không có fixture endgame. Không suy ra nguyên nhân duy nhất hoặc tốc độ tổng quát từ những mẫu này.

## 3. Luồng và thiết bị

```mermaid
flowchart LR
    GUI[pygame_frontend] --> Factory[create_player]
    Factory --> Classical[Random / Heuristic / AlphaBeta / MCTS Pure]
    Factory --> Wrap[Tactical / Threat wrapper]
    Wrap --> AZ[AZPlayer]
    AZ --> MCTS[Python hoặc C++ tree]
    MCTS --> Rules[Board / Rules / Features Python]
    MCTS --> NN[AZNet predict]
    NN --> MCTS
    Classical --> Result[move]
    MCTS --> Result
    Result --> GUI
```

`pygame_frontend` tạo player tại `ui/pygame_frontend.py:117-145`; `_request_ai_move` copy board, chạy `select_move` ở thread rồi chuyển queue (`:205-229`), loop đọc queue và áp dụng move (`:489-515`). Pygame frontend này có thể vẫn bị tranh chấp GIL/CPU; chưa đo độ đáp ứng. `ui/pygame_app.py` là frontend khác, gọi tác tử đồng bộ, không được gán mặc định cho frontend trên.

Các agent cổ điển tính trên CPU; native patterns nếu được chọn là C++ CPU, không phải GPU. `az_v0`, `az_v1_tactical`, `az_v1_threat` dùng AZPlayer; model mặc định CUDA nếu `torch.cuda.is_available()`, ngược lại CPU (`az/model.py:148-176`); phần luật, feature và tree vẫn CPU, kể cả native (`az/mcts.py:330-407`). Model được load trong constructor, không trong `select_move`; UI kiểm tra metadata bằng một lần load CPU rồi tạo player và load lại một lần lúc setup. `predict` chuyển sang `eval()` nếu cần và dùng `torch.no_grad()`, **không phải** `torch.inference_mode()` (`az/model.py:86-104`). Không có bằng chứng model bị đặt sai thiết bị trong mẫu đo.

`az/backend.py:112-142`: `auto` có thể chọn Python khi không tìm thấy compiler/native hoặc build lỗi, có cảnh báo; yêu cầu `cpp` tường minh thất bại thay vì fallback. Extension import được trong môi trường này, và phép đối chứng tạo trực tiếp `NativeMCTS`; điều đó không chứng minh GUI đã chọn C++ trong mọi lần chạy. Các binding C++ không cho thấy GIL-release guard (`native/gomoku_mcts_native.cpp:204-219`); đây là quan sát source, chưa phải phép đo tranh chấp GIL.

## 4. Kết quả định lượng

| Normal bàn trống | Backend | Device | Mean ms | Median ms | P95 ms | Max ms | Sim/s |
|---|---|---|---:|---:|---:|---:|---:|
| Random, n=5 | Python | CPU | 0,121 | 0,016 | 0,429 | 0,529 | — |
| Heuristic, n=5 | Python | CPU | 6,739 | 6,625 | 7,178 | 7,274 | — |
| AZ v0, n=3 | Python | CPU | 9.282,871 | 8.898,996 | 10.208,362 | 10.353,847 | 21,55 |
| AZ v0, n=3 | Python | CUDA | 353,089 | 357,655 | 380,826 | 383,400 | 566,43 |
| AZ v0, n=3 | C++ | CPU | 10.305,652 | 10.435,244 | 10.651,087 | 10.675,070 | 19,41 |
| AZ v0, n=3 | C++ | CUDA | 452,664 | 435,212 | 507,697 | 515,751 | 441,83 |

Các lượt AZ trên đều 200 simulations và 200 NN calls. RSS là snapshot tiến trình đã import Torch, không phải bộ nhớ riêng mỗi agent; CSV ghi 506,6–873,9 MiB tùy thời điểm. Peak allocated PyTorch CUDA cho hai ô CUDA lần lượt 10,26 và 12,14 MiB, không gồm CUDA context hay VRAM của chương trình khác.

**Ma trận thăm dò 1 mẫu/ô:** AZ v0 Python/CUDA Normal: 362,159 / 235,167 / 181,605 ms cho 0 / 12 / 40 plies; Renju: 1.832,260 / 2.773,310 / 1.523,702 ms. Tactical và Threat tại 40 plies kích hoạt override, 0 simulations; không so trực tiếp latency đó với lượt 200 simulations. MCTS Pure có 0 simulations tại cả hai bàn 40 plies, nên không diễn giải là throughput rollout. Ba timeout là AlphaBeta Normal 40 plies và MCTS Pure Renju 0/12 plies; không có latency chính xác. Xem toàn bộ `agents_warmed.csv`.

**Rules:** tại các vị trí Renju Black, `forbidden_cold` median 0,0733 / 14,9936 / 12,4467 ms theo thứ tự 0/12/40 plies; Normal lần lượt 0,0002 / 0,0003 / 0,0002 ms. `Board.copy` median 0,0007–0,0008 ms. Đây là phép gọi tách rời, không được nhân số lần gọi hay quy thành phần trăm một nước mà không profile workload tương ứng.

**Profile Normal Python/CUDA:** trong lượt có profiler 0,531 s, `predict` `az/model.py:86` chiếm 0,402 s tích lũy (75,7%); `MCTS.request` `az/mcts.py:88` 0,052 s (9,8%); `MCTS.receive` `az/mcts.py:158` 0,074 s (13,9%); `_select_child` `az/mcts.py:279` 0,035 s (6,6%) nằm trong request. `receive` gộp expansion và backup, không tách được từ số này.

**Profile Renju Python/CUDA:** trong 3,278 s có profiler, `MCTS.request` 2,798 s (85,4%); `forbidden_moves` 2,738 s (83,5%), `_open_three_groups` 2,298 s (70,1%), `_open_four_groups` 2,128 s (64,9%); `predict` 0,436 s (13,3%). Các trị số tích lũy lồng nhau. Toàn bộ `numpy.ndarray.copy` là 0,039 s self (1,2%) nhưng bao gồm các bản sao khác, không thể gán hết cho `Board.copy`. 12 mẫu monitor trong lượt profile cho GPU toàn hệ thống 2–12%, VRAM toàn hệ thống 1.370–1.406 MiB, RSS tiến trình 852,9–859,4 MiB. Trung bình CPU toàn hệ thống theo 16 core logic: `[0.5, 0.0, 0.0, 2.1, 5.5, 1.5, 0.5, 31.0, 1.6, 0.5, 0.0, 0.5, 0.0, 1.1, 2.1, 3.2]%`; mẫu thưa, chịu ảnh hưởng scheduler và ứng dụng khác, không phải CPU riêng tiến trình.

## 5. Việc cần đo trước quyết định tối ưu

1. Dựng corpus đầu/giữa/cuối trận hợp lệ cho cả hai màu và luật, nhiều seed; giữ checkpoint hash, opening, backend, thread, số simulations, noise và temperature cố định. Chạy xen kẽ, đủ lặp để báo P95 và khoảng tin cậy.
2. So CPU/CUDA và Python/C++ đúng cùng corpus, đồng bộ CUDA; đo utilization theo tiến trình nếu công cụ hỗ trợ và tách transfer/synchronization khỏi kernel bằng trace. Giữ raw samples, không chỉ summary.
3. Instrument riêng selection, expansion, evaluation, backup, win/legal/forbidden và copy không cộng các thời gian lồng nhau. Profile theo trạng thái và cache hit/miss; kiểm chứng profiler overhead.
4. Đo startup và frame responsiveness trên GUI thật, bao gồm reset/back khi worker chưa hoàn tất. Thử thay đổi riêng từng yếu tố với differential tests, parity và quality gates của SPEC; không thay ngân sách 200 simulations để tạo speedup.
