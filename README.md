# Trí tuệ nhân tạo nâng cao — Advanced AI

**Bài tập thực hành và đồ án cuối kỳ | Trường Đại học Sài Gòn (SGU)**

![SGU](https://img.shields.io/badge/University-SGU-blue)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-Optimization-00599C?logo=cplusplus)

Repository tổng hợp bài tập nhóm của học phần **Trí tuệ nhân tạo nâng cao**, từ tác tử thông minh, tìm kiếm, tối ưu và bài toán ràng buộc đến tìm kiếm đối kháng và học tăng cường tự chơi.

## Thông tin học phần

| Thông tin | Nội dung |
| --- | --- |
| Trường | Đại học Sài Gòn (SGU) |
| Khoa | Công nghệ thông tin |
| Học phần | Trí tuệ nhân tạo nâng cao |
| Lớp | DNT1241 |
| Giảng viên hướng dẫn | Đỗ Như Tài |

### Thành viên nhóm

| STT | Họ và tên | MSSV |
| :---: | --- | --- |
| 1 | Nguyễn Hoàng Huy | 3124720028 |
| 2 | Mai Thu Hường | 3124720031 |
| 3 | Mai Phúc Khang | 3124720032 |

## Đồ án nổi bật — Gomoku AlphaZero 11×11

[![Gomoku gameplay](AlphaZero_Gomoku/report/gomoku_gameplay.png)](AlphaZero_Gomoku/)

Đồ án xây dựng AI chơi Gomoku bằng AlphaZero, kết hợp ResNet, Monte Carlo Tree Search và self-play; hỗ trợ hai bộ luật Normal/Renju, giao diện Pygame, các tác tử cổ điển, native backend C++ và hệ thống đánh giá tournament.

| **75.000** | **2.400** | **2,54×** | **1.500** |
| :---: | :---: | :---: | :---: |
| Bản ghi Normal qua nhiều run | Ván T35 chạy lại | Speedup C++ trong benchmark 8 ván | Ván fine-tuning Renju |

Trong lần chạy lại T35, AZ v0 đạt 50/100 trận thắng trước Heuristic và 98/100 trước MCTS Pure ở Normal fixed budget. Đây là kết quả trong protocol đã ghi, không chứng minh sức chơi vượt trội tổng quát. 75.000 là số game records trong snapshot SQLite qua nhiều run, không phải lineage checkpoint liên tục đã được xác minh.

**[Xem đồ án và hướng dẫn chơi →](AlphaZero_Gomoku/README.md)**

| Tài nguyên | Liên kết |
| --- | --- |
| Báo cáo cuối kỳ | [PDF](AlphaZero_Gomoku/report/bao_cao_final_20261124.pdf) · [Markdown](AlphaZero_Gomoku/report/report.md) |
| Đặc tả kỹ thuật | [SPEC.md](AlphaZero_Gomoku/SPEC.md) |
| Kết quả thực nghiệm | [experiment_results.csv](AlphaZero_Gomoku/experiment_results.csv) |
| Chi tiết công việc | [working_details.csv](AlphaZero_Gomoku/working_details.csv) |
| Phân tích | [3 notebook](AlphaZero_Gomoku/notebooks/) |
| Đánh giá T35 | [Báo cáo chạy lại](AlphaZero_Gomoku/docs/t35-rerun-20261124.md) |

## Danh mục bài thực hành

| Lab | Chủ đề | Nội dung | Notebook tiêu biểu |
| :---: | --- | --- | --- |
| 01 | [Agent](lab01%20-%20Agent/) | Tác tử phản xạ, Robot Vacuum, Gridhunt, Lunar Lander | [Notebook 1](lab01%20-%20Agent/robot_vacuum.ipynb) · [Notebook 2](lab01%20-%20Agent/gridhunt_mini_assignment.ipynb) · [Notebook 3](lab01%20-%20Agent/lunar_lander.ipynb) |
| 02 | [Searching](lab02%20-%20Searching/) | BFS, DFS, A*, heuristic và tìm đường mê cung | [Notebook 1](lab02%20-%20Searching/01_trees.ipynb) · [Notebook 2](lab02%20-%20Searching/04_Maze_BFS_vs_A_Star.ipynb) · [Notebook 3](lab02%20-%20Searching/Ex1_Maze.ipynb) |
| 03 | [Local Search](lab03%20-%20local%20search/) | Hill Climbing, Simulated Annealing, N-Queens, TSP | [Notebook 1](lab03%20-%20local%20search/Maze_Example_LocalSearch.ipynb) · [Notebook 2](lab03%20-%20local%20search/n_queens.ipynb) · [Notebook 3](lab03%20-%20local%20search/traveling_salesman_problem.ipynb) |
| 04 | [CSP](lab04%20-%20csp/) | Constraint Satisfaction, Backtracking, tô màu đồ thị | [Notebook 1](lab04%20-%20csp/CSP_graph_coloring_example.ipynb) · [Notebook 2](lab04%20-%20csp/n_queens.ipynb) |
| 05 | [Game AI](lab05%20-%20game/) | Minimax, Alpha-Beta, Monte Carlo, UCB1, Connect 4 và Dots and Boxes | [Notebook 1](lab05%20-%20game/tictactoe_alpha_beta_tree_search.ipynb) · [Notebook 2](lab05%20-%20game/assignment_connect4.ipynb) · [Notebook 3](lab05%20-%20game/assignment_dots_and_boxes.ipynb) |

Mỗi thư mục lab có README riêng với danh sách bài tập và ví dụ. Lab 05 là bước nối từ thuật toán tìm kiếm đối kháng đến đồ án Game AI.

## Cấu trúc repository

```text
SGU-TriTueNhanTaoNangCao/
├── lab01 - Agent/
├── lab02 - Searching/
├── lab03 - local search/
├── lab04 - csp/
├── lab05 - game/
├── AlphaZero_Gomoku/
├── requirements.txt
└── README.md
```

## Cài đặt và sử dụng

### Bài thực hành — Python 3.12

Clone repository và tạo môi trường ảo (Windows PowerShell):

```powershell
git clone https://github.com/Huyyy23/SGU-TriTueNhanTaoNangCao.git
cd SGU-TriTueNhanTaoNangCao
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd "lab02 - Searching"
..\.venv\Scripts\jupyter-lab.exe
```

Linux/macOS: dùng `python3.12 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt` ở root; sau khi vào lab, chạy `../.venv/bin/jupyter-lab`.

Trong PyCharm hoặc VS Code, chọn interpreter của môi trường ảo. Mở notebook từ thư mục lab tương ứng để giữ đường dẫn dữ liệu đúng.

### Đồ án Gomoku — Python 3.10

Các thí nghiệm sử dụng Python 3.10.6. Để không làm thay đổi môi trường lab, dùng môi trường riêng. Từ thư mục gốc trên Windows:

```powershell
py -3.10 -m venv .venv-gomoku
.venv-gomoku\Scripts\python.exe -m pip install -r AlphaZero_Gomoku\requirements.txt
cd AlphaZero_Gomoku
..\.venv-gomoku\Scripts\python.exe -m ui.pygame_app --mode human-vs-ai --human-color black --agent az --ruleset normal
```

Có weights chơi Normal và Renju trong Git; không cần huấn luyện lại để chơi. GPU và backend C++ là tùy chọn. Xem [README đồ án](AlphaZero_Gomoku/README.md) để biết CLI, tournament, kiểm thử và hướng dẫn native build. SQLite, log và checkpoint huấn luyện đầy đủ được lưu cục bộ, không phải tất cả đều có trong bản clone.

## Nguồn tài liệu và ghi công

Các notebook thực hành tham khảo [Introduction to Artificial Intelligence — Michael Hahsler](https://github.com/mhahsler/Introduction_to_Artificial_Intelligence). README Lab 01 ghi nhận nguồn © 2025–2026 Michael Hahsler và giấy phép [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) của tài liệu gốc. Điều khoản đó không mặc nhiên là giấy phép cho mọi phần do nhóm phát triển.

Đồ án AlphaZero tham khảo Silver et al., [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://doi.org/10.1126/science.aar6404), Science (2018).

---

Repository phục vụ học tập và nghiên cứu tại Trường Đại học Sài Gòn.
