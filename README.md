<div align="center">

<img src="assets/microduck-logo.svg" width="68" alt="MicroDuck Logo" />

# MicroDuck × Qwen-VL

**用自然语言指挥单机与多机 MicroDuck 在 MuJoCo 中跨房间搜寻并返回**

<sub>Qwen3-VL-4B 看图选技能 · 几何执行器建图规划 · 官方 50 Hz 双足步态 · 2–4 机协同</sub>

<br />

<p>
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb">
    <img src="https://img.shields.io/badge/Colab-单机演示-0D8A82?style=for-the-badge&logo=googlecolab&logoColor=white" alt="单机 Colab 演示" />
  </a>
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb">
    <img src="https://img.shields.io/badge/Colab-多机协同_(2--4只)-142642?style=for-the-badge&logo=googlecolab&logoColor=white" alt="多机 Colab 演示" />
  </a>
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb">
    <img src="https://img.shields.io/badge/Colab-官方基线-475569?style=for-the-badge&logo=googlecolab&logoColor=white" alt="官方 MicroDuck 基线" />
  </a>
  <a href="https://huggingface.co/atlasmarkz/microduck-skill-agent">
    <img src="https://img.shields.io/badge/HuggingFace-模型权重-B45E09?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 模型权重" />
  </a>
</p>

<br />

<img src="assets/microduck-navigation-demo.gif" width="100%" alt="单机 MicroDuck 跨房间找蓝球并返回起点（5x 播放）" />

<sub><b>单机跨房间找蓝球并返回（Seed 98107 · 5× 播放）</b> — 实际用时 <code>114.5 s</code>，四步闭环 <code>explore → approach → return_home → done</code>，终点距起点 <code>8.1 cm</code>、<code>0</code> 碰撞 · <a href="assets/microduck-navigation-demo.json">逐步日志</a></sub>

<br /><br />

<table>
  <tr>
    <td align="center" width="25%"><h3>77 / 80</h3><sub>单机闭环完成率<br/>（LoRA 73/80 · 规则 77/80）</sub></td>
    <td align="center" width="25%"><h3>32 / 32</h3><sub>全新布局因果检验<br/>（反馈开启 26→32, p=0.031）</sub></td>
    <td align="center" width="25%"><h3>10 / 10</h3><sub>双机协同物理到达<br/>（0 重叠 p=0.0078 · 0 碰撞）</sub></td>
    <td align="center" width="25%"><h3>40.6 s</h3><sub>2 机 2×2 实跑完成<br/>（较单机 114.5 s 提速 2.8×）</sub></td>
  </tr>
</table>

</div>

---

## 🦆 多机协同实跑（2–4 只 MicroDuck）

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/multi-duck-2ducks-demo.gif" width="100%" alt="2 只 MicroDuck 2x2 房间协同演示" />
      <br />
      <b>2 机 · 2×2 房间</b><br />
      <sub><code>2.2 s</code> 发现目标 · <code>40.6 s</code> 全队返航 · <code>0</code> 重叠 / <code>0</code> 碰撞</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/multi-duck-4ducks-demo.gif" width="100%" alt="4 只 MicroDuck 3x3 九房间协同演示" />
      <br />
      <b>4 机 · 3×3 九房间</b><br />
      <sub><code>46.6 s</code> 全队返航 · 覆盖 <code>5</code> 房间 · <code>0</code> 重叠 / <code>0</code> 碰撞</sub>
    </td>
  </tr>
</table>

---

## 🧩 系统架构

<div align="center">
  <img src="assets/architecture-overview.png" width="100%" alt="MicroDuck × Qwen-VL 系统架构图" />
</div>

<br />

<table>
  <tr>
    <td width="33%" valign="top">
      <b>① VLM 技能决策</b><br />
      <sub><code>Qwen3-VL-4B</code> 读取第一视角 RGB 与中英文指令，每步输出结构化技能 JSON。</sub>
    </td>
    <td width="33%" valign="top">
      <b>② 几何执行与安全校验</b><br />
      <sub>深度建图、前沿 A* 路径规划、净空停车与状态回传，驱动官方 <code>50 Hz</code> ONNX 步态。</sub>
    </td>
    <td width="33%" valign="top">
      <b>③ 多机场景与通信协同</b><br />
      <sub>通过 <code>MjSpec.attach</code> 装配 2–4 只机器人共享 VLM，支持去中心化广播与中心化分区。</sub>
    </td>
  </tr>
</table>

---

## 📊 实验结果

### 单机 80 任务控制消融

| 控制配置 | 总计 | 走近返回 | 定距移动 | 跨房间找球 |
| :--- | :---: | :---: | :---: | :---: |
| 冻结 Qwen3-VL-4B（仅基本动作） | `0/80` | 0/16 | 0/16 | 0/48 |
| 冻结模型 + 技能与导航框架 | `25/80` | 0/16 | 0/16 | 25/48 |
| 同一框架 + 结束规则 | **`77/80`** | **16/16** | **16/16** | **45/48** |
| 同一框架 + LoRA（`lang-v2`） | **`73/80`** | **16/16** | **16/16** | 41/48 |

> [!NOTE]
> 在 32 个全新布局的配对因果检验中，仅开启定距移动完成反馈即把成功率从 **26/32 提升至 32/32**（`p = 0.031`）。详见 [单机实验记录](experiments/lang-v1/summary.md) · [详细对比](docs/improvement-evidence.md)。

<br />

### 多机 58 轮受控基准（全新未见布局 · 同房间出发）

<div align="center">
  <img src="assets/multi-duck-benchmark.png" width="100%" alt="58 轮多机 MicroDuck 受控基准结果" />
</div>

<br />

| 场景 · 配置 | 发现 | 到达 | 返回 | 发现耗时 | Makespan | 重叠 | 碰撞 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2×2 · `1-Duck` | 7/10 | 7/10 | 5/10 | 41.5 s | 81.7 s | 0 | 0 |
| 2×2 · `2-Duck Indep.`（无通信） | 9/10 | 8/10 | `4/10` | 29.5 s | 89.0 s | `10` | `59` |
| 2×2 · `2-Duck Decent.`（DM³-Nav 风格） | **10/10** | **10/10** | **7/10** | **20.3 s** | **73.9 s** | **0** | **0** |
| 2×2 · `2-Duck Central.`（Co-NavGPT 风格） | **10/10** | **10/10** | **7/10** | 21.2 s | **73.9 s** | **0** | **0** |
| 3×3 · `1-Duck` / `2-Duck` | 3/6 | 3/6 | 2/6 | 72.6 / 74.9 s | 100.1 s | 0 / 6 | 0 |
| 3×3 · `4-Duck Central.` | **5/6** | **4/6** | **3/6** | **53.4 s** | **99.0 s** | 16 | 12 |

> [!TIP]
> **协同优于单纯堆数量**：无通信双机反而拉低返回率并产生 59 步碰撞；去中心化广播与中心化分工均达 **10/10 到达、0 重叠（`p = 0.0078`）、0 碰撞**（Makespan `p = 0.0156`）；4 机将 9 房间发现率推高至 **5/6**。详见 [多机实验记录](experiments/multi-duck-v1/summary.md) · [原始 JSON](experiments/multi-duck-v1/results.json)。

---

## 🚀 在线体验与本地复现

| 入口 | 内容 | 运行环境 |
| :--- | :--- | :---: |
| [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb) **单机交互演示** | 四组对照回放 + 实时中文对话控制 | Colab T4 |
| [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb) **多机协同演示** | 2–4 只 MicroDuck · 2×2 / 3×3 · 三种协同模式 | Colab T4 |
| [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb) **官方 MicroDuck 基线** | 10 个官方策略演示 + 方向键试驾（免下载 VLM） | CPU / GPU |

```bash
pip install -e '.[vision-torch,simulation]' && python -m microduck_qwen.vision download
bash scripts/record_demo_world.sh adapters/lang-v2 98107   # 录制单机演示
python experiments/multi-duck-v1/run_benchmark.py          # 复现 58 轮多机基准
```

---

<div align="center">
  <sub>
    <a href="microduck_qwen/">源码</a> ·
    <a href="notebooks/">Notebooks</a> ·
    <a href="scripts/">脚本</a> ·
    <a href="docs/AGENT_TRAINING.md">训练与环境说明</a> ·
    <a href="experiments/">实验记录</a> ·
    <a href="LICENSE">MIT License</a> ·
    <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a>
  </sub>
</div>
