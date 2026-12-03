# Báo cáo tối ưu hiệu năng Gomoku

## Trạng thái

Đã tối ưu một hot path của luật Renju và thêm cảnh báo khi AlphaZero tự chuyển sang CPU. Các mẫu đối chứng cho thấy thời gian giảm trên những trạng thái được đo. Kết luận hiệu năng vẫn là thăm dò vì mới có một vị trí AZ được đo lặp và chưa kiểm tra đầy đủ cấu hình đối chứng.

Công việc chưa hoàn tất. Chưa thay đổi batching hoặc đồng bộ inference, và chưa có quality gate để tích hợp tree reuse. Ma trận benchmark có một mẫu mỗi ô, ba ô timeout, không có vị trí cuối trận thực và không có đủ số liệu tài nguyên trước và sau. Chưa chạy toàn bộ regression suite.

## Thay đổi đã giữ

- `gomoku/rules/renju.py`, `_open_four_groups`. Chỉ xét bốn cửa sổ sáu ô có thể chứa ô neo trong bốn ô giữa. Kiểm tra biên và hai đầu trước khi tạo tập quân. Đầu vào vẫn là lưới `int8`, điểm neo và hướng. Đầu ra vẫn là tập các nhóm bốn quân.
- `players/az_player.py`, `AZPlayer.__init__`. Giữ lựa chọn CUDA mặc định của loader. Khi caller không chỉ định device và CUDA không khả dụng, phát `RuntimeWarning` trước khi loader chọn CPU. Caller chọn CPU tường minh không bị gắn nhãn fallback.
- `ui/pygame_frontend.py`. Dùng metadata từ checkpoint mà `AZPlayer` đã tải để kiểm tra ruleset, thay vì tải và dựng thêm model trên CPU. GUI vẫn từ chối checkpoint có ruleset khác.
- `tests/test_ui.py`. Cập nhật stub player trong kiểm thử hiển thị để cung cấp metadata của checkpoint.
- `tests/test_az_player.py`. Kiểm tra cảnh báo và device CPU khi CUDA không khả dụng.

Không thay checkpoint, luật, budget 200 simulations hoặc trọng số. Không huấn luyện. Native pattern backend hiện tại không cài thuật toán forbidden Renju tương đương, nên thay nó trực tiếp sẽ không bảo đảm đúng luật.

## Kết quả đo chính

**Phạm vi.** Windows 10, RTX 4060 Laptop, PyTorch 2.14.1+cu126, checkpoint Renju `checkpoints/renju/az_renju_weights.pt`, Python MCTS, board trống, seed 1234, 200 simulations, một leaf mỗi inference. CUDA được warm-up và đồng bộ. Đo năm cặp xen kẽ thứ tự trước và sau trong cùng tiến trình. Mỗi lượt chạy đủ 200 simulations, 200 NN calls và trả cùng nước `(7, 5)`.

| Chỉ số | Trước | Sau |
|---|---:|---:|
| Median latency mỗi nước | 1.893,45 ms | 1.382,87 ms |
| Khoảng latency | 1.813,30 đến 2.344,25 ms | 1.106,91 đến 1.644,90 ms |
| Simulations mỗi giây tại median latency | 105,63 | 144,63 |
| Peak CUDA allocated của PyTorch | 10,26 MiB | 10,26 MiB |


Median đo được nhanh hơn khoảng **1,37 lần** cho workload trên. Mẫu trước và sau không chồng lấp, nhưng thời gian tăng theo thứ tự đo và đây chỉ là một vị trí. Profile trước và sau đều cho thấy `forbidden_moves` chiếm phần lớn thời gian. Trong profile sau, `forbidden_moves` chiếm 1,295 trên 1,779 giây tích lũy và `_open_four_groups` chiếm 0,713 giây bên trong phần đó. Profile có overhead và không dùng để tính speedup. Không suy rộng kết quả sang backend C++, các vị trí khác hoặc chơi thực tế.

Microbenchmark `forbidden_moves` tạo rules object mới cho từng mẫu. Trên hai vị trí Renju 12 và 40 plies, median lần lượt là 15,42 xuống 7,25 ms và 13,06 xuống 6,12 ms. Mỗi điểm có năm mẫu xen kẽ. Bàn trống không cho khác biệt có ý nghĩa. File `renju_before_after.csv` lưu từng mẫu và khoảng đo. Không cộng thời gian microbenchmark vào latency mỗi nước.

## GUI và số luồng

Đã mở cửa sổ `PygameFrontend` thực, thiết lập ván AI đấu AI bằng code, và để GUI tạo worker và chơi nước. Đây không phải tái hiện thao tác chọn menu bằng chuột. `gui_before.json` ghi CUDA `cuda:0`, C++ MCTS, 10 intra-op, 10 inter-op, và khoảng 38 đến 39 thread của tiến trình. Các mẫu trong lúc tính nước ghi CPU tiến trình tối đa 46,5% theo thang một core và GPU toàn hệ thống 1 đến 11%. Một mẫu GPU là 7%. **Không tái hiện được CPU 100%** với lần đo này. `nvidia-smi` đo GPU toàn hệ thống, không tách riêng tiến trình GUI.

Một lượt trước và sau trong GUI lần lượt mất 2,064 và 1,223 giây. Hai lượt dùng C++ MCTS, cùng seed và cùng nước, nhưng chỉ có một mẫu và có warm-up, hệ thống nền, thời gian sampling khác nhau. Không dùng hai số này để kết luận speedup.

`threads_before.csv` đo batch một trên CPU với năm mẫu, ba inference mỗi mẫu, sau ba lượt warm-up. Intra-op 1, 2, 4, 8, 16 được đo với inter-op bằng 1. Inter-op 1, 2, 4, 8, 16 được đo với intra-op bằng 1. Đây không phải toàn bộ 25 tổ hợp. Median intra-op 4 là 10,42 ms/inference, khoảng 9,53 đến 13,16 ms. Median intra-op 8 là 60,55 ms, khoảng 18,87 đến 70,14 ms. Kết quả cho thấy cần điều tra oversubscription, nhưng chưa đủ để đổi số thread mặc định trên mọi máy. Kết quả là CPU batch một, không áp dụng trực tiếp cho GPU hoặc training.

GUI không còn dựng model CPU để đọc metadata. Phép đo startup năm cặp xen kẽ mô phỏng đường cũ bằng cách tải thêm checkpoint CPU trước khi chạy đường mới. Median mô phỏng đường cũ là 34,19 ms, khoảng 31,27 đến 34,62 ms. Median đường mới là 23,97 ms, khoảng 22,54 đến 25,70 ms. Đây là phép đo setup của một AZ player trên máy hiện tại, không phải latency mỗi nước. Dữ liệu ở `gui_startup_paired.csv`.

Đã thử gộp hai tensor đầu ra thành một lần chuyển GPU sang CPU. Median của năm mẫu, mỗi mẫu 20 inference, là 1,336 ms với code hiện tại và 1,305 ms với phương án gộp. Khoảng đo chồng lấp. Không giữ phương án này và không khẳng định tăng tốc. Dữ liệu ở `inference_candidates.csv`.

## Kiểm thử và tính đúng đắn

- `.venv/Scripts/python.exe -m pytest -q tests/test_rules_renju.py tests/test_renju_integration.py tests/test_native_mcts.py tests/test_az_player.py::test_cpu_fallback_warns_when_cuda_is_unavailable` đã chạy và cho **25 passed**.
- `.venv/Scripts/python.exe -m pytest -q tests/test_az_player.py tests/test_agent_factory.py tests/test_ui.py tests/test_model.py` đã chạy và cho **50 passed, 2 skipped**. Pygame phát một cảnh báo deprecation từ dependency.
- Sau khi sửa startup, `.venv/Scripts/python.exe -m pytest -q tests/test_ui.py tests/test_az_player.py tests/test_agent_factory.py` cho **40 passed, 2 skipped**. Một cửa sổ Pygame thực cũng nhận được nước hợp lệ từ worker với 200 simulations.
- Sau thay đổi cuối, `.venv/Scripts/python.exe -m pytest -q tests/test_rules_renju.py tests/test_renju_integration.py tests/test_native_mcts.py tests/test_mcts.py` cho **33 passed**.
- Đối chiếu `_open_four_groups` cũ và mới trên 4.840 tổ hợp ô neo và hướng của 10 lưới sinh ngẫu nhiên. Kết quả khớp. Đối chiếu đầy đủ forbidden mask của ba trạng thái Renju và xác nhận lưới không bị sửa.
- `tests/test_native_mcts.py` kiểm tra Python và C++ MCTS với cùng rules Python. Nó không chứng minh parity của một forbidden engine C++ riêng. Chưa có forbidden engine C++ mới trong thay đổi này.
- Chưa chạy toàn bộ regression suite, differential corpus rộng hơn hoặc đánh giá thống kê chất lượng nước đi. Kết quả kiểm thử hiện có không chứng minh equivalence cho mọi trạng thái.

## Dữ liệu và cách đọc

- `performance-optimization-20261203/benchmark_final.csv` chứa 42 ô thăm dò cho bảy agent, hai luật và ba trạng thái, gồm số trước, sau tối ưu Renju và sau thay đổi startup GUI. Mỗi ô chỉ có một mẫu mỗi lần. Mỗi lần sau có 39 ô hoàn tất và ba ô timeout tính cả khởi tạo subprocess. Không suy ra P95, confidence interval hoặc speedup ổn định. Các cột tài nguyên không đo được để trống.
- `agents_before_after.csv` và `agents_after_gui.csv` lưu raw kết quả ma trận. `az_renju_before_after.csv` lưu 10 lượt đối chứng. `renju_before_after.csv` lưu microbenchmark. `threads_before.csv` lưu mẫu số luồng. Các log tương ứng và `gui_before.json`, `gui_after.json` nằm cùng thư mục.
- CPU của từng ô sau thay đổi lấy từ chênh lệch CPU time của tiến trình. Độ phân giải bộ đếm Windows không phù hợp các lượt rất ngắn, nên các giá trị 0% hoặc trên 100% không chứng minh agent rảnh hoặc dùng nhiều core.
- RAM sau thay đổi là RSS snapshot của tiến trình đã import Torch, không phải peak hoặc RAM riêng của agent. VRAM là peak allocated của PyTorch, không gồm CUDA context hay ứng dụng khác. GPU utilization trước và sau từng ô không được đo và để trống.
- Ma trận dùng cùng checkpoint và vị trí lưu trong `performance-audit-20261203/positions.json`. Trạng thái 40 plies không được chứng minh là cuối trận. Các tác tử tactical có thể chọn nước tức thời với 0 simulations, không so trực tiếp với lượt 200 simulations.

## Phần còn mở

1. Đo độ phản hồi GUI bằng công cụ tương tác hệ điều hành, gồm reset hoặc back trong lúc worker đang tính. Phép đo hiện tại thiết lập ván bằng code.
2. Đo CPU, GPU, RAM và VRAM theo tiến trình trên corpus nhiều trạng thái, đủ lặp và có vị trí cuối trận. Đo lại các timeout thay vì coi chúng là latency.
3. So sánh batching và chuyển tensor với policy, value, legal mask, số simulations và thứ tự search cố định. Chỉ giữ phương án khi có cả speedup và parity.
4. Thiết kế differential tests cho native forbidden engine nếu triển khai. Đánh giá quality gate và statistical parity trước khi thay đổi tree reuse hoặc thứ tự tìm kiếm.
5. Chạy đầy đủ regression và parity suite trong môi trường phù hợp trước khi coi toàn bộ tác vụ là hoàn tất.

Nhật ký quyết định nằm tại `performance-optimization-20261203/decisions.tsv`. Các dòng đầu dùng giờ ước lượng, không phải timestamp thực. Dòng đính chính trong TSV ghi rõ giới hạn này.
