<h1 align="center">
  <img src="assets/microduck-logo.svg" width="40" height="40" align="absmiddle" alt="">&nbsp; MicroDuck × Qwen-VL
</h1>

<p align="center"><b>用中文指挥单机与多机仿真机器人跨房间找球、走近并返回起点</b><br>
Qwen3-VL 看图选择下一步技能，MuJoCo 中的规划器和官方 50 Hz 步态负责移动与协同。</p>

<p align="center">
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb"><b>在 Colab 试单机 Qwen 演示</b></a>
  &nbsp;·&nbsp;
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb"><b>在 Colab 试多机协同演示（2–4 只）</b></a>
  &nbsp;·&nbsp;
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb">试原始 MicroDuck</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/atlasmarkz/microduck-skill-agent">公开模型权重</a>
</p>

<p align="center">
  <img src="assets/microduck-navigation-demo.gif" width="100%" alt="MicroDuck 仿真实录：跟随小鸭子的第三视角、模型第一视角、俯视轨迹与找蓝球后返回起点的四步决策">
</p>

一次单机 MuJoCo 仿真实录，**5× 播放**，实际用时约 115 秒。机器人跨房间找到蓝球，走近后返回起点，最终相距约 **8 cm**。左侧是跟随小鸭子的第三视角，只给观众看；右侧是模型读取的相机图像、俯视轨迹和当前决策。由 `python -m microduck_qwen.record_readme_demo record` 和 `compose` 生成。[逐步记录](assets/microduck-navigation-demo.json) · [早期录像](assets/explore-rooms-4b-v1.gif)

## 在浏览器里试

| 演示 | 你可以做什么 | 环境 |
| --- | --- | --- |
| [官方 MicroDuck](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb) | 只展示官方内容：原始仓库介绍、33 个 RL 任务的奖励与训练配置、在仿真里实跑 10 个官方策略，以及方向键试驾官方步态的遥控台 | Colab GPU 渲染（没有 GPU 时自动用 CPU），无需模型权重 |
| [MicroDuck × Qwen-VL（单机）](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb) | 用自然语言控制单台机器人：打开就能看 8 个任务、四种控制方式的对照实录；再往下可实时用中文指挥，支持连续对话和中途追问，同屏看第三视角、模型第一视角与轨迹 | 对照实录无需运行；实时控制需 Colab GPU，首次下载约 9 GB |
| [MicroDuck × Qwen-VL（多机协同）](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb) | 在同一 MuJoCo 场景中运行 **2–4 只** 50 Hz MicroDuck（2×2 或 3×3 房间），共享 4-bit `Qwen3-VL-4B (lang-v2)`，自由切换无通信、去中心化（DM³-Nav 风格）与中心化（Co-NavGPT 风格）三种协同模式并导出 GIF | Colab T4 GPU，实时渲染多机俯视角 + 每机第一视角 + 通信日志 |

单机两份 Notebook 使用同一个 2×2 场景。2026-11-20 在全新的 Colab T4 运行时上从头运行：默认任务连续两轮完成 `explore → approach → return_home → done`，每步模型决策约 1.3–2.1 秒，安装与下载共约 5 分钟。基线版在 Colab CPU 上手动动作 10/10 完成。2026-11-25 在新的 T4 会话上复查两份改版后的 Notebook：默认任务约 2 分钟完成，距起点 8 cm；10 个官方策略全部跑通；控制台在屏幕内约每秒刷新 6–7 次（3 路轮询时测得）。第 1 格会打印 OpenGL 渲染器，GPU 运行时应显示 `Tesla T4` 等显卡名，显示 `llvmpipe` 说明退回了软件渲染。会议演示前，先跑完预热，再执行一轮默认任务。

## 系统如何工作

<p align="center">
  <img src="assets/architecture-overview.png" width="100%" alt="Qwen 选择技能，规划器根据深度图建图并经 ONNX 步态执行的系统架构">
</p>

1. **看图选技能**：Qwen3-VL-4B + LoRA 根据相机图像、中文指令和动作历史，输出一个技能 JSON。
2. **规划并移动**：执行器用深度图建图，再用前沿探索、A* 路径和官方 ONNX 步态控制机器人。净空不足时停车。
3. **重新观察**：每一步结束后重新取图。训练时用专家纠正错误，只有通过物理验证的轨迹进入训练数据。[训练说明](docs/AGENT_TRAINING.md)

图示源文件和论文版分别见 [架构图源文件](assets/paper/architecture_overview.html) 和 [TikZ](assets/paper/architecture_acl.tex)。

## 单机实验结果

在两组种子的 2×2 房间仿真中，对 80 个留出任务进行独立执行评测。

| 配置 | 全部任务 | 跨房间找球 |
| --- | ---: | ---: |
| 改进前 | 52/80（65%） | 20/48 |
| 改进后 | **69/80（86%）** | **41/48（85%）** |

提升主要来自建图与导航执行层。整体提升经 McNemar 成对检验（`p=0.002`），样本不足以区分后续的小幅变化。位姿与安全真值来自仿真，尚无真机验证。`done` 是模型对任务状态的判断，实验成功与否由执行评测判定。[实验记录](experiments/lang-v1/summary.md) · [相关研究](docs/related-work.md)

### 控制框架与 LoRA 的作用

另一组 80 个任务来自 16 个全新布局，按仿真状态检查是否到达目标、返回起点及发生碰撞。每组都让模型自己跑到结束，并记录完整位姿（`scripts/pipelines/eval-free-run.sh`，2026-11-25）。

| 控制配置 | 按仿真状态评分 | 走近并返回 | 定距移动 | 跨房间找球 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 Qwen3-VL-4B，只能输出基本动作 | 0/80 | 0/16 | 0/16 | 0/48 |
| 同一冻结模型 + 技能、建图导航与校验 | 25/80 | 0/16 | 0/16 | 25/48 |
| 同一框架 + 结束规则，无额外训练 | **77/80** | 16/16 | 16/16 | 45/48 |
| 同一框架 + LoRA（`lang-v2`） | 73/80 | 16/16 | 16/16 | 41/48 |

- **框架**：从 0 到 25。只有基本动作时，跨房间找球为 0/48，即使事后替模型选择结束时刻也没有改善，机器人离目标最近时的中位距离仍为 3.4 m。无框架时，首轮 2661 次决策中没有一次输出停止，45% 的前进请求因不安全被拒绝。这个实验的「只输出基本动作」仍在用 Qwen，和上面的手动 Colab 是两个对照。
- **结束规则**：25 → 77。冻结模型常常不给出结束判断，有 30 题用完 5 步仍未结束任务，走近返回和定距移动因此全部失败。两行规则（只在确认返回后允许 `done`，不重复同一移动）补上了这一点。
- **LoRA 与结束规则**：逐题比较，只有规则成功的 5 题，只有 LoRA 成功的 1 题，差别不显著（McNemar `p=0.22`）。LoRA 的 7 次失败中，5 次是执行器因净空不足停车，2 次是对英文指令反问。在这组任务上，LoRA 带来的提升可以由结束规则替代。但规则是看过同一批种子的失败后写的，尚未用新种子验证。

此前的评测在模型第一次偏离参考动作时截断，当时记为 27、68、74。不截断后，冻结模型被截断的 49 题中只有 1 题成功。[详细比较](docs/improvement-evidence.md) · [实验记录](experiments/lang-v1/summary.md)

## 多机协同演示与受控评测（2–4 只 MicroDuck）

基于 `MjSpec.attach` 多实例命名空间装配与 XL330 舵机力矩限幅（`0.64 Nm`，参考 [ros-claw/microduck](https://github.com/ros-claw/microduck)），我们在同一 MuJoCo 世界中运行 **2–4 只独立 50 Hz 步态的 MicroDuck**，各自渲染 `640×360` 第一视角 RGB-D，并共享一个 4-bit `Qwen3-VL-4B (lang-v2)` 规划器。

### 实跑演示录屏（seed 98107，Colab T4）

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/multi-duck-2ducks-demo.gif" width="100%" alt="2 只 MicroDuck 在 2×2 房间中心化协同找蓝球实录"><br>
      <b>2 机 2×2 房间</b>：2.2 s 首次发现蓝球，<b>40.6 s</b> 完成返回（单机 114.5 s），0 重叠 / 0 碰撞，6 次 Qwen 调用
    </td>
    <td width="50%" align="center">
      <img src="assets/multi-duck-4ducks-demo.gif" width="100%" alt="4 只 MicroDuck 在 3×3 九房间中心化协同找蓝球实录"><br>
      <b>4 机 3×3（9 房间）</b>：<b>46.6 s</b> 完成返回，覆盖 5 房间，0 重叠 / 0 碰撞，14 次 Qwen 调用
    </td>
  </tr>
</table>

### 58 轮全新未见布局受控基准（`multi-duck-v1`）

为避免空间起跑优势，**所有机器人都从同一个起始房间 `start_room` 出发**，每个全新种子查询 `start_room` 中唯一缺失的颜色球（仅存在于一个非起始房间）。协同范式分别借鉴 **Co-NavGPT**（中心化全局房间互斥分配 + 召回广播）与 **DM³-Nav**（无中心节点，通过点对点 `CLAIM_ROOM` / `ROOM_CLEARED` / `TARGET_SIGHTED` 广播去重），而非直接移植原论文 HM3D 代码。完整数据与脚本见 [实验汇总](experiments/multi-duck-v1/summary.md) · [原始结果 JSON](experiments/multi-duck-v1/results.json) · [复现脚本](experiments/multi-duck-v1/run_benchmark.py)。

<p align="center">
  <img src="assets/multi-duck-benchmark.png" width="100%" alt="58 轮多机 MicroDuck 受控基准结果：2×2 协同消融与 3×3 规模扩展">
</p>

**实验 A：2×2 协同模式消融（10 个全新种子 `99500–99509`，95.0 s 上限）**

| 配置 | 首次发现 | 物理到达 (≤37.5 cm) | 完整返回 + `done` | 右删失发现时间 | Makespan | 房间重叠总计 | 机间碰撞步数 (50 Hz) | 消息数/轮 | Qwen 调用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_1duck` | 7/10 | 7/10 | 5/10 | 41.5 s | 81.7 s | 0 | 0 | 0.0 | 2.9 |
| `indep_2duck`（无通信） | 9/10 | 8/10 | 4/10 | 29.5 s | 89.0 s | 10 | 59 | 0.0 | 5.9 |
| `decent_2duck`（DM³-Nav 风格） | **10/10** | **10/10** | **7/10** | **20.3 s** | **73.9 s** | **0** | **0** | 3.6 | 5.7 |
| `central_2duck`（Co-NavGPT 风格） | **10/10** | **10/10** | **7/10** | 21.2 s | **73.9 s** | **0** | **0** | 3.0 | 5.7 |

**实验 B：3×3（9 房间）团队规模扩展（6 个全新种子 `99600–99605`，115.0 s 上限）**

| 配置 | 首次发现 | 物理到达 | 完整返回 + `done` | 右删失发现时间 | Makespan | 非起始房间覆盖 | 走廊中转重叠 | 机间碰撞步数 | 消息数/轮 | Qwen 调用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_1duck` | 3/6 | 3/6 | 2/6 | 72.6 s | 100.1 s | 2.17 | 0 | 0 | 0.0 | 2.3 |
| `central_2duck` | 3/6 | 3/6 | 2/6 | 74.9 s | 100.1 s | 2.50 | 6 | 0 | 2.5 | 3.7 |
| `central_4duck` | **5/6** | **4/6** | **3/6** | **53.4 s** | **99.0 s** | **3.50** | 16 | 12 | 4.8 | 7.5 |

- **无通信双机反而拖累完成率**：`indep_2duck` 虽把发现率从 7/10 提至 9/10，但完整返回降至 **4/10**（低于单机 5/10），Makespan 拖慢至 89.0 s，并产生 10 次重复进房和 59 步机间碰撞（seed `99507`，最小间距 0.12 m）。
- **去中心化广播匹敌中心化分工**：`decent_2duck` 与 `central_2duck` 均实现 **10/10 物理到达、7/10 完整返回、0 重叠**（配对精确双侧符号检验 vs `indep_2duck`：8/10 改善、0 变差，`p=0.0078`）、**0 机间碰撞**与 **73.9 s Makespan**（7/10 更快、`p=0.0156`）；右删失发现时间相对单机减半（41.5 s → 20.3–21.2 s，`p=0.0625`）。
- **失败归因与物理扩展瓶颈**：协同双机在 2×2 未完成的 3 轮（`99500`/`99504`/`99505`）均已在 64–73 s 物理到达唯一目标球（25.4–27.8 cm），仅因长回程触及 95 s 仿真上限（所有 30 轮通过用例返回误差均 ≤16.6 cm）。3×3 扩展至 4 机将目标发现推高至 **5/6**、覆盖房间升至 **3.50**，同时暴露出 4 机同房间出发时的门洞中转拥堵（16 次中转重叠，seed `99605` 出现 12 步碰撞）。
- **实验边界**：多机实验与障碍绕行实验同样使用仿真位姿与已知房间拓扑进行 A* 与动态避让膨胀（0.44 m），结合校准第一视角 RGB-D 感知；无全局位姿下的板载 ToF/里程计去中心化定位仍待真机与后续工作验证。

## 本地复现

Windows 需要 Python 3.12 和匹配的 NVIDIA CUDA 驱动。准备好官方仿真资产，并从模型仓库下载 `lang-v2` 目录至 `adapters/lang-v2`。[本地环境与资产说明](docs/AGENT_TRAINING.md) · [权重下载](https://huggingface.co/atlasmarkz/microduck-skill-agent/tree/main/lang-v2)

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -e '.[vision-torch,simulation]'
.venv/Scripts/python.exe -X utf8 -m microduck_qwen.vision download
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

```bash
# 录制单机默认场景（seed 98107）
bash scripts/record_demo_world.sh adapters/lang-v2 98107

# 复现单机 80 个留出任务的评测（需准备 data/lang-v2）
bash scripts/eval_world.sh adapters/lang-v2 data/lang-v2 eval

# 复现 58 轮多机协同基准（建议 Colab T4 或本地 CUDA GPU）
python experiments/multi-duck-v1/run_benchmark.py
```

[源码](microduck_qwen/) · [Colab Notebook](notebooks/) · [评测与训练脚本](scripts/) · [实验记录](experiments/) · [许可证](LICENSE) · [第三方来源](THIRD_PARTY_NOTICES.md)
