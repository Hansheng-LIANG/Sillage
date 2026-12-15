# Sillage

**面向具身智能的活态多层 OpenUSD 仿真世界与因果灾前/灾后数据基础设施**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![OpenUSD](https://img.shields.io/badge/Scene_Format-OpenUSD_5--Layer-orange.svg)](docs/architecture.md)

[English README](README.md) · [系统架构](docs/architecture.md) · [三档复现手册](docs/quickstart.md) · [6 主题实测汇总](docs/benchmark_results.md) · [外部依赖与协议](docs/assets_and_dependencies.md)

> **Sillage**（法语 `/si.jaʒ/`：余痕、尾迹）——既指行人在建筑中长期日常活动留下的真实物理痕迹（门开角、推车位移、桌面物件、水渍），也指灾前建筑先验在废墟拓扑中延续留存的因果余痕。

---

## 1. 目标与初心

现有的具身智能与机器人仿真数据基建普遍存在两大结构性痛点：

1. **难以可扩展、不重复地构造“活着”的真实环境**：多数室内生成器只是把资产一次性摆进单层房间，且绑定某一个下游任务；没有机器人进入时，世界完全静止。而真实建筑是模块化拼接的多层系统——从房间、翼区、楼层到整栋楼先确定空间几何，再反推功能与风格并填充家具，同时不同角色的行人在楼宇里长期自主生活，持续改变门、推车、桌面物品、照明与地面状态，与下游机器人/任务完全解耦。
2. **灾后环境缺少因果先验**：现有灾后数据集多为手工或随机摆拍废墟，割裂了“灾前正常环境”与“灾后断壁残垣”的物体级对应关系。而真实灾后现场一定是从一个正在运行的良好环境经由物理塌落演化而来的。

**Sillage** 在统一的 **OpenUSD 5 层组合 + PhysX** 基座上，用 **`L1 → L2 → L3 → L4` 四层因果生命周期** 同时解决这两个核心难点：

```mermaid
flowchart LR
    Shell["空楼几何壳体\n(尺寸 / 楼层 / 核 / 采光)"] -->|"空楼反推 +\n不规则翼区分房"| L1["L1 · 完好 5 层 OpenUSD\n(6 大主题全对齐)"]
    L1 -->|"无机器人 SimLife +\n统一 3D 空间扰动场"| L2["L2 · 日常运行快照(t)\n(0.0 m 恢复 + L1→L2 账本)"]
    L2 -->|"快照分叉\n4 批时序 PhysX 烘焙"| L3["L3 · 因果灾后世界\n(0 挪位自然 D7 + OBB 空隙)"]
    L3 -->|"冻结几何\n多变体采样"| L4["L4 · 搜救多变体任务\n(L2 连续人员 + N 组幸存者)"]
```

![6 大主题走廊总览](docs/assets/six_themes_corridors.jpg)
*全部 6 大建筑主题（综合医院、办公科研、宿舍公寓、仓储轻工、商业综合体、酒店住宅）均由空楼几何直接反推生成，具备均匀多联走廊照明与鲜明材质色温。*

---

## 2. 核心功能

- **底向上拼接 + 空楼反推的多层模块化生成（`program_planner.py` / `wing_partition.py` / `building_v2.py`）**
  - 仅凭空楼几何特征（长宽、层数、层高、廊宽、采光面、电梯/中庭核）即可自动反推最合理的建筑功能，也可指定主题约束生成。
  - 纯 NumPy 不规则翼区咬合分房（含 L 形/阶梯形多边形）+ 三层拓扑校验（需求邻接图、共享墙图、可通行门洞图）。
  - 覆盖 **6 大主题 × 6 房间角色 = 36 套数据驱动家具组配方**，逐件校验多边形轮廓与门扇扫掠净空；面积 `> 28 m²` 的大房间自动叠加互补次家具组；桌面小件由 `configs/assets/receptacle_priors.json` 驱动，严格区分语义分组（`group_id`）与物理支撑（`parent_prop_id` / `snap_to_support`）。
- **无机器人自主运转的 SimLife 行为体系（`behavior_system.py`）**
  - 每栋楼内置 6 位差异化角色跨楼层自主运行（楼梯 + 电梯），支持共享资源锁争抢（`ResourceLedger`）与 **5 类可持久化、可快照恢复的环境副作用**：铰链门开角留存、按真实尺寸防碰撞校验的推车/轮椅/托盘车/行李车移位、桌面小件投放与回收、房间照明回路开关、楼层隔离动态湿滑水渍生成与保洁清理。
  - 任意时刻 `t` 支持 `0.0 m` 误差磁盘快照/恢复，并导出自包含的 `L2` `WorldSpec` 与 `L1 → L2` 变化账本。
- **统一 3D 空间扰动场（`spatial_fields.py`）**
  - 扰动作为环境空间自身的属性，不依赖机器人存在：3D AABB 门洞风场直接驱动动态刚体、楼层严格隔离的湿滑摩擦补丁、由铰链门实时开角调制导通率的跨房间烟尘扩散场、以及基于真实凹多边形外墙法向的逆光眩光场。
- **快照分叉因果灾变与零仿真离线查询（`causal_planner.py` / `physics_baker.py` / `traversability3d.py` / `queries/offline.py`）**
  - 彻底摒弃“挪物体到洞口上方”的演示捷径（`natural_in_place=True`，`relocated = 0`），自动在有家具荷载的楼板区开设自然破洞，并按 RubbleSim 思路分 `0..3` 四批时序释放 PhysX 烘焙，烘焙后 30s 静置漂移 `0.0 mm`。
  - 基于 3D OBB 竖向切片恢复被朴素 AABB 抹掉的斜板下方可爬行空隙（`void_pockets`）。
  - 无需启动仿真器即可执行双段生命周期差分 `diff_lifecycle(L1, L2, L3)`，并同时输出连续 L2 人员评估与冻结几何 `L4` 多组搜救变体。

---

## 3. 实测效果（RTX 4090 全 6 主题端到端验证）

| 主题 | 房间数（不规则） | L1 / L3 30s 静置漂移 | 铰链门探针 | 活态移动 / 骨骼缺失 | 中点恢复误差 | 跨层塌穿件数（`reloc=0`） | OBB 恢复爬行空隙 | Stage 泄漏 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hospital_clinic`（医院） | 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **20** | **90** | **0** |
| `office_lab`（办公科研） | 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **21** | **49** | **0** |
| `dorm_apartment`（宿舍） | 21 (9) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **19** | **98** | **0** |
| `warehouse_factory`（仓储） | 14 (7) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **17** | **72** | **0** |
| `retail_mall`（商业综合体） | 24 (8，含中庭) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **18** | **84** | **0** |
| `hotel_residence`（酒店） | 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **15** | **52** | **0** |

**因果 `L1 → L2 → L3` 跨层自然塌穿实测对比（医院分诊厅 & 酒店大堂）：**

![医院 L1 与 L3 对比](docs/assets/hospital_l1_vs_l3.jpg)
![酒店 L1 与 L3 对比](docs/assets/hotel_l1_vs_l3.jpg)
*上图酒店大堂完整呈现了 Sillage 的核心因果链路：日常运行 `L2` 阶段侍者将黄铜行李车推出大堂至走廊；`L3` 灾变发生时，二层大床与胡桃木行李架从楼板破洞自然砸入空出的大堂原位（0 挪位捷径，烘焙后 30s 静置 `0.0 mm` 漂移）。*

**门开角门控的动态烟尘扩散对照（门闭 `0°` vs 门开 `75°`）：**

![门控烟尘扩散对照](docs/assets/smoke_door_control.jpg)
*药房内同源烟雾：门闭 `0°` 时走廊烟尘浓度仅 `0.040`（RGB MAE `0.098`）；门开 `75°` 后烟雾顺门洞扩散至走廊，浓度升至 `0.605`（RGB MAE `72.149`）。*

完整量化表与更多视觉案例见 [docs/benchmark_results.md](docs/benchmark_results.md)。

---

## 4. 三档复现与跑通流程

无需 GPU 或 Isaac Sim 即可在普通电脑上 30 秒内跑通完整逻辑链路：

### Tier 0 — 纯 Python（约 30 秒，无 GPU、无 OpenUSD）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 2 秒直接查询随仓附带的医院 L1 -> L2 -> L3 离线样例
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# 从零跑通空楼反推 -> 建楼 -> SimLife 活态 -> 快照分叉灾变 -> 生命周期差分
sillage themes
sillage plan --theme hospital_clinic --out outputs/plan.json
sillage build --theme hospital_clinic --spec-only --out outputs/L1
sillage run --spec outputs/L1 --duration 120 --snapshot-at 60 --spec-only --out outputs/live
sillage branch --l2 outputs/live/L2_snapshot --l1 outputs/L1 --spec-only --out outputs/L3
sillage inspect --world outputs/L3
```

### Tier 1 — 纯 OpenUSD 5 层编译（约 2 分钟，无需 Isaac Sim）

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q
python examples/01_empty_shell_to_usd.py
python examples/02_simlife_and_l2_snapshot.py
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/04_custom_embodiment_and_hdf5.py
```

### Tier 2 — NVIDIA Isaac Sim 5.1 GPU 物理与 RTX 渲染

参考 [docs/quickstart.md](docs/quickstart.md) 与 [configs/env.example.sh](configs/env.example.sh) 配置环境变量与可选外部资产包，通过 `scripts/run_all_themes_isaac.py` 一键复现全 6 主题 GPU 物理烘焙与 RTX 渲染。

---

## 5. 依赖仓库、开源协议与引用

- **开源协议**：本项目采用 **Apache-2.0** 协议（见 [LICENSE](LICENSE)）。运行依赖（OpenUSD / Isaac Sim 5.1 / Isaac Lab / Pydantic / NumPy / h5py）、可选外部资产与生成服务（PolyHaven CC0 / GRScenes-100 / NVIDIA Isaac Assets / Hunyuan3D 2.0 / Qwen VLM）及方法参考（MANSION / ProcTHOR / SimLife / RubbleSim / DisasterWorld）的清晰边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md)。
- **作者署名**：**北京理工大学 Hansheng LIANG**（`Hansheng LIANG, Beijing Institute of Technology`）

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Living Multi-Floor OpenUSD Worlds and Causal Pre/Post-Disaster Data Infrastructure},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {0.1.0},
  license      = {Apache-2.0}
}
```
