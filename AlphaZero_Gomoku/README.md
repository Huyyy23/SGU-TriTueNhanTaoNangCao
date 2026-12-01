# Gomoku 11×11 — AlphaZero Game AI

**Hệ thống AI chơi cờ Gomoku bằng học tăng cường tự chơi, Monte Carlo Tree Search và mạng nơ-ron sâu.**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-AlphaZero-EE4C2C?logo=pytorch&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-Native%20Backend-00599C?logo=cplusplus)
![Pygame](https://img.shields.io/badge/Pygame-GUI-green)
![SQLite](https://img.shields.io/badge/SQLite-Experiment%20Logging-003B57?logo=sqlite)

Đồ án cuối kỳ học phần **Trí tuệ nhân tạo nâng cao** — Khoa Công nghệ thông tin, Trường Đại học Sài Gòn (SGU).

Dự án triển khai AlphaZero trên bàn cờ 11×11, hỗ trợ hai bộ luật Normal và Renju, so sánh với các thuật toán tìm kiếm cổ điển, tối ưu hiệu năng bằng C++ và xây dựng hệ thống đánh giá có thể truy vết kết quả. Người dùng có thể chơi trực tiếp với AI bằng checkpoint có sẵn mà không cần huấn luyện lại.

| **75.000** | **2.400** | **2,54×** | **1.500** |
| :---: | :---: | :---: | :---: |
| Game records Normal trong snapshot SQLite | Ván tournament T35 chạy lại | Speedup self-play C++/Python trong benchmark 8 ván | Ván fine-tuning Renju |

> 75.000 là số bản ghi qua nhiều run trong một snapshot database, không phải số ván thuộc một lineage checkpoint đã xác minh. T35 ban đầu và lần chạy lại mỗi đợt gồm 2.400 ván.

[Chơi ngay / Cài đặt](#cài-đặt) · [Kết quả thực nghiệm](#kết-quả-thực-nghiệm) · [Báo cáo PDF](report/bao_cao_final_20261124.pdf) · [Dữ liệu CSV](experiment_results.csv) · [Notebooks](notebooks/)

## Tính năng

- Bàn cờ 11×11, luật Normal và Renju (kiểm tra nước cấm của Đen).
- Human vs AI và AI vs AI bằng Pygame hoặc CLI.
- Các tác tử Random, Heuristic, Alpha-Beta, MCTS Pure và AlphaZero.
- AlphaZero v0 và các biến thể có tactical/threat guidance.
- Self-play, replay buffer, data augmentation theo tám phép đối xứng, checkpoint và resume.
- Backend Python và C++ tùy chọn; multiprocessing và batched inference.
- Tournament cân bằng màu, ngân sách mô phỏng hoặc thời gian, log SQLite và đánh giá W/D/L, score, Elo pairwise.

## Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Board 11x11 / Normal / Renju] --> B[4 planes: board features]
    B --> C[ResNet 6 blocks x 64 filters]
    C --> D[Policy: 121 actions]
    C --> E[Value: -1 to 1]
    D --> F[MCTS / PUCT]
    E --> F
    A --> F
    F --> G[Self-play games]
    G --> H[Replay buffer: state, policy, outcome]
    H --> I[Training / Adam]
    I --> C
    I --> J[Checkpoint / Arena]
    J --> K[GUI / CLI / Tournament]
    G --> L[SQLite experiment logs]
    K --> L
```

| Thành phần AlphaZero | Thiết kế |
| --- | --- |
| Input | Tensor 4×11×11: quân mình, quân đối thủ, mask nước cấm, màu hiện tại |
| Backbone | ResNet 6 residual blocks × 64 filters |
| Policy head | 121 logits, mask nước hợp lệ khi tìm kiếm |
| Value head | Scalar tanh trong [-1, 1] |
| Search | MCTS với PUCT; mặc định 200 simulations/nước |
| Learning | Policy cross-entropy + value MSE, Adam, self-play targets |
| Data augmentation | 8 phép quay/phản chiếu đồng bộ state và policy |

Tách riêng Board/Rules, model, search và agent giúp kiểm thử tính đúng đắn của luật và thay thế backend mà không cần thiết kế lại toàn bộ hệ thống.

## Kết quả thực nghiệm

### Tournament T35 — chạy lại ngày 24/11/2026

| Nhóm | Số ván | Tác tử dẫn đầu T35 cũ | Tác tử dẫn đầu lần chạy lại |
| --- | ---: | --- | --- |
| Normal, fixed budget | 1.500 | Heuristic (100%) | AZ v1 threat (81,4%) |
| Renju, fixed budget | 600 | Heuristic (100%) | Heuristic (83,3%) |
| Normal, 1 giây/nước | 300 | AZ v1 threat (93,5%) | AZ v1 threat (77,8%) |

Mỗi cặp có 100 ván, 50 ván mỗi màu. Lần chạy lại ghi nhận **0 nước bất hợp lệ** trong cả ba nhóm.

| Cặp đấu (góc nhìn AZ) | T35 cũ W/D/L | Chạy lại W/D/L |
| --- | ---: | ---: |
| Normal AZ v0 vs Heuristic | 0/0/100 | 50/0/50 |
| Normal AZ v0 vs MCTS Pure | 1/0/99 | 98/0/2 |
| Normal AZ v1 threat vs AlphaBeta | 100/0/0 | 100/0/0 |
| Renju AZ vs Heuristic | 0/0/100 | 50/0/50 |

Nguồn: [T35 rerun](docs/t35-rerun-20261124.md). Score tính theo (W + 0,5D)/N; khác win rate khi có hòa. Các pool luật và ngân sách được giữ riêng. Checkpoint/backend giữa hai đợt có thay đổi; không quy kết toàn bộ chênh lệch cho riêng training. Bàn trống và tác tử tất định có thể tạo các quỹ đạo lặp; kết quả chưa chứng minh AlphaZero vượt Heuristic một cách tổng quát.

### Huấn luyện và tối ưu

| Hạng mục | Kết quả ghi nhận |
| --- | --- |
| Normal 1.000 ván | 20 vòng, 4.000 bước tối ưu; tổng training loss 5,1937 → 4,09124 |
| Normal các continuation | Các mốc checkpoint 25k/40k/50k/60k; không cộng các nhánh chồng lấp |
| Normal SQLite | 75.000 game records, 1.500 metric rows qua nhiều run |
| Fine-tuning Renju | 1.500 ván, 30 vòng, 6.000 bước tối ưu |
| Native MCTS self-play | Speedup 2,54× trong benchmark 8 ván trên RTX 4060 Laptop |
| Native optimization | Giảm overhead ngoài inference 5,75× trong cùng benchmark |

Loss giảm không đồng nghĩa sức chơi tăng. C++ tăng throughput nhưng chưa xác lập tương đương trên mọi quỹ đạo ngẫu nhiên. Chi tiết: [benchmark C++](docs/cpp-real-world-benchmark.md), [kiểm toán checkpoint](docs/az-80k-checkpoint-forensics.md), [báo cáo](report/report.md).

## Cấu trúc và tài liệu

| Thành phần | Vai trò |
| --- | --- |
| `gomoku/` | Board, luật chơi, biểu diễn trạng thái |
| `az/` | Neural network, MCTS, self-play, replay và trainer |
| `players/` | Các tác tử và agent factory |
| `ui/` | Giao diện Pygame |
| `scripts/` | CLI chơi, train, build native, tournament |
| `configs/` | Cấu hình Normal/Renju |
| `models/`, `checkpoints/` | Weights và định danh mô hình |
| `tests/` | Kiểm thử |
| [`notebooks/`](notebooks/) | Phân tích training, tournament, tối ưu |
| [`experiment_results.csv`](experiment_results.csv) | Kết quả và nguồn thực nghiệm |
| [`working_details.csv`](working_details.csv) | Chi tiết công việc |
| [`report/`](report/) | Báo cáo cuối kỳ |
| [`docs/`](docs/) | Hướng dẫn và bằng chứng kỹ thuật |

## Hướng dẫn sử dụng

Phần dưới giữ lại các lệnh cài đặt, chơi và kiểm thử từ README hiện có để giảng viên có thể clone và sử dụng dự án.

## Clone repository

```powershell
git clone https://github.com/Huyyy23/SGU-TriTueNhanTaoNangCao.git
cd SGU-TriTueNhanTaoNangCao
```

Cài môi trường ảo và dependency từ thư mục gốc repository. Sau đó vào `AlphaZero_Gomoku` để chạy game. Trên Windows, biến `$python` trỏ đến `.venv\Scripts\python.exe` ở thư mục gốc; trên macOS/Linux gọi `../.venv/bin/python`.

Đồ án xây dựng trò Gomoku trên bàn 11×11 với luật Normal và Renju, giao diện Pygame, CLI, các tác tử tìm kiếm cổ điển và mạng AlphaZero. Hướng dẫn này giúp giảng viên cài đặt, mở trò chơi bằng checkpoint có sẵn và chạy các kiểm tra nhỏ mà không huấn luyện lại.

## Cài đặt

Cài Python 3.10. Python 3.10.6 là môi trường đã dùng cho các thí nghiệm. Tạo môi trường ảo tại thư mục gốc repository và cài dependency của Gomoku:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r AlphaZero_Gomoku\requirements.txt
cd AlphaZero_Gomoku
$python = "..\.venv\Scripts\python.exe"
```

Trên macOS hoặc Linux, tạo và cài môi trường ảo từ thư mục gốc repository, sau đó chạy game từ `AlphaZero_Gomoku`:

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -r AlphaZero_Gomoku/requirements.txt
cd AlphaZero_Gomoku
```

PyTorch cài bản CPU từ PyPI. GPU NVIDIA là tuỳ chọn và cần bản PyTorch CUDA tương ứng. GUI cần máy có màn hình.

Trên macOS hoặc Linux, sau khi vào `AlphaZero_Gomoku`, đặt `PYTHON=../.venv/bin/python` rồi dùng các lệnh tương ứng:

```sh
$PYTHON -m ui.pygame_app --mode human-vs-ai --human-color black --agent az --ruleset normal
$PYTHON scripts/play.py --mode human-vs-ai --human-color black --agent az --ruleset normal
$PYTHON -m pytest -q
```


## Chơi trò chơi

Khởi động GUI với người chơi cầm Đen và AlphaZero cầm Trắng theo luật Normal. GUI dùng checkpoint generation Normal nếu generation cục bộ có mặt; nếu không, GUI dùng weights Normal được commit trong repository. Khi chọn luật Renju, GUI chọn weights Renju.

```powershell
& $python -m ui.pygame_app --mode human-vs-ai --human-color black --agent az --ruleset normal
```

Đổi luật sang Renju và dùng checkpoint Renju có sẵn:

```powershell
& $python -m ui.pygame_app --mode human-vs-ai --human-color black --agent az --ruleset renju --checkpoint checkpoints/renju/az_renju_weights.pt
```

Chọn Renju và tác tử bằng các cờ `--ruleset` và `--agent`. Tác tử có sẵn gồm `random`, `heuristic`, `alphabeta`, `mcts-pure`, `az`, `az_v0`, `az_v1_tactical`, và `az_v1_threat`. AZ dùng checkpoint theo luật đã chọn. GUI không nhận checkpoint thì báo lỗi nếu thiếu weights phù hợp.

Chạy hai máy đấu nhau trong GUI:

```powershell
& $python -m ui.pygame_app --mode ai-vs-ai --ruleset normal --black-agent az --white-agent heuristic
```

Chơi qua terminal với người đấu AI theo luật Normal:

```powershell
& $python scripts/play.py --mode human-vs-ai --human-color black --agent az --ruleset normal
```

CLI nhận luật và tác tử riêng cho hai bên. Renju GUI dùng checkpoint Renju; terminal AZ cần truyền weights Renju rõ ràng:

```powershell
& $python scripts/play.py --mode ai-vs-ai --black-agent az --black-checkpoint checkpoints/renju/az_renju_weights.pt --white-agent heuristic --ruleset renju
```

Đổi màu người chơi bằng `--human-color black` hoặc `--human-color white`. Dùng `--black-agent` và `--white-agent` để đặt tác tử riêng cho từng bên. Với AlphaBeta, `--depth` đặt độ sâu. Với MCTS Pure, `--rollouts` đặt số rollout. Các nước cấm Renju được kiểm tra qua bộ luật, không phụ thuộc tác tử.

## Checkpoint có sẵn

Repository cung cấp weights Normal tại `models/az_normal_weights.pt` và weights Renju tại `checkpoints/renju/az_renju_weights.pt`. Các file này được dùng khi chơi; bạn không cần huấn luyện lại. Checkpoint đầy đủ để tiếp tục huấn luyện và replay buffer nằm trong `checkpoints/normal/`, nhưng không được đóng gói trong Git clone. Không dùng đường dẫn checkpoint training trong hướng dẫn chơi.

Có thể truyền weights khác cho CLI bằng `--checkpoint PATH`, hoặc đặt riêng bằng `--black-checkpoint PATH` và `--white-checkpoint PATH`. Để kiểm tra hash của weights mặc định:

```powershell
& $python -c "import hashlib; from pathlib import Path; [print(p, hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in ['models/az_normal_weights.pt', 'checkpoints/renju/az_renju_weights.pt']]"
```

## Kiểm thử và thử nghiệm nhỏ

Chạy toàn bộ test suite:

```powershell
& $python -m pytest -q
```

Kiểm tra rules, model, UI và tác tử riêng lẻ:

```powershell
& $python -m pytest -q tests/test_rules_normal.py tests/test_rules_renju.py tests/test_model.py tests/test_ui.py tests/test_agent_factory.py
```

Chạy self-play thử nghiệm với config tạm, output checkpoint tạm và SQLite riêng. Lệnh huấn luyện ghi các file đó, nên không chạy nó trên dữ liệu thí nghiệm chính:

```powershell
$smoke = [guid]::NewGuid().ToString('N')
& $python scripts/train.py --config configs/normal.yaml --fresh --iterations 1 --games 2 --simulations 2 --backend python --out-dir "checkpoints/smoke-$smoke" --db "data/smoke-$smoke.sqlite" --run-id "smoke-$smoke"
```

Chạy tournament hai ván trong SQLite riêng:

```powershell
$smoke = [guid]::NewGuid().ToString('N')
& $python scripts/tournament.py --agents random,heuristic --games 2 --budget sims:1 --backend python --db "data/tournament-smoke-$smoke.sqlite"
```

Mỗi lần chạy dùng tên duy nhất để tránh ghi đè kết quả thí nghiệm cũ. Self-play minh họa tạo model tạm và cần mạng tải weights lúc cài dependency. Lệnh này không cần thiết để chơi game.


## Backend C++ tuỳ chọn

Python là backend mặc định an toàn nhất cho cài đặt mới. C++ là tuỳ chọn, yêu cầu compiler và extension được build cho đúng Python ABI. Để build, chạy `& $python scripts/build_gomoku_native.py --module mcts` hoặc `--module patterns`. Không cần C++ để chạy trò chơi, luật, tests Python, self-play hoặc tournament. Các cờ `--backend python` chọn Python tường minh cho train và tournament.

## Dữ liệu thực nghiệm

`experiment_results.csv` là bảng thống nhất, mỗi dòng mô tả một kết quả hoặc chỉ số, có nguồn, mục đích, kết luận và ghi chú; file mã hóa UTF-8 BOM để mở bằng Excel. Với dòng tournament, các cột thắng/hòa/thua và `Tỷ lệ điểm của A (%)` là kết quả của tác tử A; điểm tính `(thắng + 0.5 × hòa) / số ván × 100`, khác với tỷ lệ thắng. Hai cột thắng khi Đen/Trắng là số ván thắng của A khi cầm màu tương ứng. Dòng metric và ablation ghi chỉ số và giá trị tương ứng; ô trống nghĩa là số liệu chưa được công bố hoặc không có trong nguồn.

Mỗi dòng trỏ đến `Nguồn trong Git` và khi có đến `Nguồn SQLite local`. T35 chạy lại được đối chiếu với từng game trong SQLite local; Normal 75k và Renju 1.500 được đối chiếu với database và training metrics. Normal 1.000 ván được đối chiếu với JSONL gốc. T35 ban đầu được chép từ bảng trong báo cáo vì database local không có games ngày 14/11. Tactical 25k, chặn Renju và một số đánh giá checkpoint được lấy từ audit/report, không có record từng game trong clone Git. Đường dẫn `data/` và `.audit/` chỉ hoạt động trên máy nghiên cứu có artifact đó; các thư mục này bị bỏ khỏi Git clone. Báo cáo PDF và bảng diễn giải có trong `report/`.

## Notebook phân tích

Ba notebook trong [`notebooks/`](notebooks/) đọc kết quả đã lưu, không huấn luyện hoặc chạy lại tournament:

1. [Self-play và huấn luyện](notebooks/01_selfplay_training_analysis.ipynb): số liệu training, checkpoint và loss.
2. [Đánh giá tournament](notebooks/02_tournament_evaluation.ipynb): kết quả đối kháng, màu quân, luật và checkpoint.
3. [Tối ưu và Renju](notebooks/03_optimization_and_renju_analysis.ipynb): benchmark và phân tích fine-tuning Renju.

Từ thư mục `AlphaZero_Gomoku`, cài thêm các dependency phân tích vào môi trường Python đã tạo rồi mở JupyterLab:

```powershell
& $python -m pip install jupyterlab ipykernel nbformat nbclient pandas matplotlib
& $python -m jupyter lab notebooks
```

Trên macOS/Linux dùng `$PYTHON` thay cho `& $python`. Chọn kernel của môi trường này và chạy các cell theo thứ tự. `experiment_results.csv`, `working_details.csv` và tài liệu được đưa vào Git; phần lớn SQLite, logs và checkpoint huấn luyện chỉ có trên máy nghiên cứu. Vì vậy bản clone có thể thiếu một số phân tích khi chạy lại; output đã lưu trong notebook thể hiện dữ liệu có tại thời điểm thực thi, không thay thế các artifact gốc. Notebook ghi rõ nguồn và giới hạn cho từng kết quả.

## Tài liệu kỹ thuật

- [SPEC.md](SPEC.md) ghi hợp đồng kỹ thuật, trạng thái kiểm chứng và giới hạn của các kết luận.
- [Báo cáo đồ án](docs/report.md) mô tả thuật toán, kết quả và nguồn checkpoint.
- [Hướng dẫn tournament](docs/tournament_guide.md) mô tả ngân sách, lưu log và tiếp tục tournament.


## Giới hạn và hướng phát triển

- Cải thiện phòng thủ và sức chơi Renju, đồng thời giảm chi phí kiểm tra nước cấm.
- Đánh giá đa dạng opening/seed trên cùng protocol và checkpoint được định danh.
- Mở rộng kiểm thử parity Python/C++ và tối ưu batching inference.
- Bảo toàn provenance của game, replay và checkpoint để hỗ trợ tái lập dài hạn.

## Tài liệu tham khảo

- Silver et al., [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://doi.org/10.1126/science.aar6404), Science (2018).
- [PyTorch](https://pytorch.org/) · [Pygame](https://www.pygame.org/) · [pybind11](https://pybind11.readthedocs.io/).

---

Đồ án nhóm phục vụ học tập và nghiên cứu tại SGU.
