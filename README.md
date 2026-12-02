<h1 align="center">
  <img src="assets/microduck-logo.svg" width="40" height="40" align="absmiddle" alt="">&nbsp; MicroDuck × Qwen-VL
</h1>

<p align="center"><b>用自然语言指挥单机与多机 MicroDuck 在 MuJoCo 中跨房间搜寻并返回</b><br>
Qwen3-VL-4B 看图选技能 · 几何执行器建图规划 · 官方 50 Hz 步态控制</p>

<p align="center">
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb"><b>单机 Colab 演示</b></a>
  &nbsp;·&nbsp;
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb"><b>多机 Colab 演示（2–4 只）</b></a>
  &nbsp;·&nbsp;
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb">原始 MicroDuck</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/atlasmarkz/microduck-skill-agent">公开模型权重</a>
</p>

## 实跑演示

### 单机跨房间找球并返回（seed 98107，5× 播放）

<p align="center">
  <img src="assets/microduck-navigation-demo.gif" width="100%" alt="单机 MicroDuck 跨房间找蓝球并返回起点">
</p>

实际用时 **114.5 s**，`explore → approach → return_home → done` 四步闭环完成，终点距起点 **8.1 cm**、0 碰撞。[逐步记录](assets/microduck-navigation-demo.json)

### 多机协同搜寻（2 机 2×2 & 4 机 3×3，seed 98107）

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/multi-duck-2ducks-demo.gif" width="100%" alt="2 只 MicroDuck 2x2 协同演示"><br>
      <b>2 机 2×2</b>：2.2 s 发现目标，<b>40.6 s</b> 完成（0 重叠 / 0 碰撞）
    </td>
    <td width="50%" align="center">
      <img src="assets/multi-duck-4ducks-demo.gif" width="100%" alt="4 只 MicroDuck 3x3 协同演示"><br>
      <b>4 机 3×3</b>：<b>46.6 s</b> 完成，覆盖 5 房间（0 重叠 / 0 碰撞）
    </td>
  </tr>
</table>

## 系统架构

<p align="center">
  <img src="assets/architecture-overview.png" width="100%" alt="MicroDuck × Qwen-VL 系统架构图">
</p>

1. **VLM 决策**：`Qwen3-VL-4B` 读取第一视角图像与指令，输出结构化技能 JSON。
2. **执行器**：深度建图、前沿 A* 路径规划、净空校验与状态反馈，驱动官方 50 Hz ONNX 步态。
3. **多机协同**：基于 `MjSpec.attach` 组合 2–4 只机器人共享 VLM，支持去中心化广播与中心化分工。

## 实验结果

### 1. 单机 80 任务控制消融（16 布局，按 MuJoCo 真值评分）

| 控制配置 | 总计 | 走近返回 | 定距移动 | 跨房间找球 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 Qwen3-VL-4B（仅基本动作） | 0/80 | 0/16 | 0/16 | 0/48 |
| 冻结模型 + 技能与导航框架 | 25/80 | 0/16 | 0/16 | 25/48 |
| 同一框架 + 结束规则 | **77/80** | 16/16 | 16/16 | 45/48 |
| 同一框架 + LoRA（`lang-v2`） | 73/80 | 16/16 | 16/16 | 41/48 |

另有 32 个全新布局成对因果测试：开启定距移动完成反馈使成功率从 **26/32 → 32/32**（`p=0.031`）。详见 [单机实验记录](experiments/lang-v1/summary.md) · [详细对比](docs/improvement-evidence.md)。

### 2. 多机 58 轮受控基准（全新未见布局，同房间出发）

<p align="center">
  <img src="assets/multi-duck-benchmark.png" width="100%" alt="58 轮多机 MicroDuck 基准结果图">
</p>

| 场景 · 配置 | 发现 | 到达 | 返回 | 发现耗时 | Makespan | 重叠 | 碰撞 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2×2 · `1-Duck` | 7/10 | 7/10 | 5/10 | 41.5 s | 81.7 s | 0 | 0 |
| 2×2 · `2-Duck Indep.`（无通信） | 9/10 | 8/10 | 4/10 | 29.5 s | 89.0 s | 10 | 59 |
| 2×2 · `2-Duck Decent.`（DM³-Nav 风格） | **10/10** | **10/10** | **7/10** | **20.3 s** | **73.9 s** | **0** | **0** |
| 2×2 · `2-Duck Central.`（Co-NavGPT 风格） | **10/10** | **10/10** | **7/10** | 21.2 s | **73.9 s** | **0** | **0** |
| 3×3 · `1-Duck` / `2-Duck` | 3/6 | 3/6 | 2/6 | 72.6 / 74.9 s | 100.1 s | 0 / 6 | 0 |
| 3×3 · `4-Duck Central.` | **5/6** | **4/6** | **3/6** | **53.4 s** | **99.0 s** | 16 | 12 |

无通信双机反而降低完成率并引入碰撞；去中心化与中心化均实现 **10/10 到达、0 重叠（`p=0.0078`）、0 碰撞**（Makespan `p=0.0156`）；4 机将 9 房间发现率提升至 **5/6**。详见 [多机实验记录](experiments/multi-duck-v1/summary.md) · [原始数据](experiments/multi-duck-v1/results.json)。

## 快速开始

| Notebook | 说明 |
| --- | --- |
| [microduck-baseline.ipynb](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb) | 官方 10 策略演示与键盘遥控（无需模型权重） |
| [microduck-qwen-live-demo.ipynb](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb) | 单机中文对话控制与四组对照回放（Colab T4） |
| [microduck-qwen-multi-demo.ipynb](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb) | 2–4 机协同演示与 GIF 录制（Colab T4） |

```bash
# 本地安装与测试（Python 3.12 + CUDA，详见 docs/AGENT_TRAINING.md）
pip install -e '.[vision-torch,simulation]'
python -m microduck_qwen.vision download

# 录制单机演示 / 复现多机 58 轮评测
bash scripts/record_demo_world.sh adapters/lang-v2 98107
python experiments/multi-duck-v1/run_benchmark.py
```

[源码](microduck_qwen/) · [Notebooks](notebooks/) · [评测脚本](scripts/) · [训练说明](docs/AGENT_TRAINING.md) · [实验记录](experiments/) · [LICENSE](LICENSE) · [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)
