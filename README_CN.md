<div align="center">

# Sillage：持续演化的活态与灾后三维物理世界引擎

Hansheng LIANG · 北京理工大学

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-e5e7eb?style=for-the-badge" alt="English"></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/中文-2563eb?style=for-the-badge" alt="中文"></a>
</p>

<p>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/Architecture-OpenUSD_5--Layer-blue" alt="Architecture"></a>
  <a href="docs/quickstart.md"><img src="https://img.shields.io/badge/Quickstart-3--Tier_Guide-teal" alt="Quickstart"></a>
  <a href="docs/benchmark_results.md"><img src="https://img.shields.io/badge/Benchmarks-6_Themes-green" alt="Benchmarks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-lightgrey" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/fig1-sillage.jpg" alt="Sillage — 多层模块化建筑、自主人群、三维空间场与因果灾后倒塌" width="100%"/>
</p>

> **Sillage** 是一个基于 OpenUSD 的室内世界生成与演化引擎：从空建筑外壳生成多层场景，在没有机器人的情况下运行自主人群与三维空间环境场，并直接从任意时刻的日常快照分叉出经物理沉降的灾后世界。

---

## 核心思想

多数室内仿真环境是围绕单一任务搭建的静态场景，灾后仿真也通常从零随机拼凑废墟，缺少灾前的建筑结构与日常状态。**Sillage** 把环境当作一个先独立运转、再发生因果演化的完整建筑来做：每一处坍塌、倾倒家具、被堵楼梯和可爬行空隙，都直接来自这栋楼灾前的真实物理状态。

<p align="center">
  <img src="docs/assets/fig2-lifecycle.jpg" alt="同一栋三层医院建筑从 L1 到 L4 的演化链路" width="100%"/>
</p>

### 1. 整栋建筑模块化组合与空楼反推（`L1`）
Sillage 不做单房间模板复制，而是从最小建筑单元自底向上组装整栋多层外壳（`房间 → 翼区 → 楼层 → 整栋楼`），包含咬合不规则房间、U 形楼梯、电梯、玻璃外窗与多层开放中庭；再根据空外壳的空间结构自顶向下反推建筑功能、楼层分区与 36 类房间角色，完成物理校验后的室内家具与桌面布置。

### 2. 无机器人自主活态与三维空间场（`L2`）
即使没有机器人进入，建筑内也会持续运转：不同角色的自主人群沿楼梯与电梯跨层活动、在窄门洞排队礼让、推动载物推车（车上物品随父物体同步移动）、取放桌面小件、开关照明并留下楼层隔离的水渍。风场、表面摩擦、受门扇开合角调制的烟雾扩散与窗口眩光都作为绑定在三维空间上的物理场独立演化，不依赖任何任务脚本。

### 3. 从日常快照原地分叉的因果灾变（`L3`）
灾后场景不是随机噪声。在任意时刻 `t` 捕获完全同步的 `L2` 快照后，Sillage 直接在原位打开承重楼板破口（`relocated = 0`），让碎块、家具和日常物品在 PhysX 中分批自由落体与碰撞沉降，直至在建筑边界内完全静止——完整保留从 `L1 → L2 → L3` 的物体身份映射、三维姿态四元数以及基于 3D OBB 切片的可爬行空隙拓扑。

### 4. OpenUSD 五层解耦与离线可溯源（`L4`）
整个世界按 5 层 OpenUSD 组织，与具体机器人本体和下游任务完全解耦。评测任务直接运行在冻结的 `L3` 物理几何上——保留灾前连续居民的真实三维位置，并按姿态半径与开洞禁区生成可通行校验的 `L4` 变体；同时可通过 `diff_lifecycle` 在纯 CPU 上逐物体区分日常变动与灾变损伤，无需启动 GPU 仿真器。

---

## 六大建筑主题

六类功能建筑均在 Isaac Sim 5.1 上完成了从空楼反推、120 s 自主活态运行到原位 PhysX 灾变烘焙的完整链路。详细的验证指标、物理审计与空间场对照实验见 [docs/benchmark_results.md](docs/benchmark_results.md)。

| 主题 | 层数 / 房间数（不规则） | L1 物体数 | 120 s 活态运行（人数 · 争抢 · 移物） | L3 跨层坠落（原 + 碎） | 日常→灾变 | 独立 USD 净空审计 |
|---|---:|---:|---|---:|---:|---:|
| `hospital_clinic`（综合医院） | 3F / 21 (11) | 112 | 6 人 · 2 次争抢 · 3 件移物 | 18 (6 + 12) | 3 | 0/15 相交（3 × 5） |
| `office_lab`（办公实验楼） | 3F / 21 (11) | 127 | 6 人 · 2 次争抢 · 3 件移物 | 19 (7 + 12) | 3 | 0/15 相交（3 × 5） |
| `dorm_apartment`（宿舍公寓） | 3F / 21 (9) | 97 | 6 人 · 3 次争抢 · 4 件移物 | 15 (3 + 12) | 3 | 0/15 相交（3 × 5） |
| `warehouse_factory`（仓储工厂） | 2F / 14 (7) | 71 | 6 人 · 3 次争抢 · 4 件移物 | 18 (6 + 12) | 2 | 0/15 相交（3 × 5） |
| `retail_mall`（购物中心） | 3F / 24 (8, 中庭) | 116 | 6 人 · 2 次争抢 · 3 件移物 | 15 (3 + 12) | 1 | 0/15 相交（3 × 5） |
| `hotel_residence`（酒店住宅） | 3F / 21 (11) | 97 | 6 人 · 3 次争抢 · 3 件移物 | 15 (3 + 12) | 0 | 0/15 相交（3 × 5） |

---

## 开发路线图

- [x] 多层不规则建筑 V2 生成器与空楼反推（6 主题、36 类房间角色）
- [x] 无机器人跨层 `SimLife` 自主人群、同步 `L2` 快照导出与精准 USD 舞台回退
- [x] 位置绑定三维空间扰动场（3D 风场、分楼层摩擦、门控烟雾扩散、真实法向眩光）
- [x] 原位 PhysX 因果灾变分叉（`L2 → L3`）、3D OBB 空隙拓扑、净空校验 `L4` 变体与离线差分查询
- [ ] 多栋建筑街区与室内外连续过渡场景
- [ ] 多机器人灾后搜救评测基准与预烘焙公开数据集

---

## 目录结构

```text
Sillage/
├── sillage/
│   ├── cli.py                # 统一命令行（themes / plan / build / run / branch / inspect）
│   ├── specs/                # WorldSpec / Structure / Scenario / WorldManifest 数据结构
│   ├── worldgen/modular/     # 多层外壳生成、不规则翼区切分与空楼反推
│   ├── worldgen/compiler/    # OpenUSD 五层编译器（建筑、家具、照明与碰撞体）
│   ├── worldgen/damage/      # 原位灾变规划、PhysX 物理烘焙与 L4 变体采样
│   ├── worldgen/navigation/  # 3D OBB 净空与楼板开洞禁行拓扑
│   ├── runtime/              # SimLife 跨层人群、3D 空间场与机器人本体适配
│   ├── queries/              # 实时 Stage 查询与零仿真 diff_lifecycle
│   └── data/                 # 随包分发的桌面承载面先验资源
├── demo_data/                # 预生成的医院 L1/L2/L3 示例清单
├── examples/                 # 最小可运行 Python 示例（01–04）
├── scripts/                  # Isaac Sim 六主题全量管线（run_all_themes_isaac.py）
├── docs/                     # 架构说明、快速上手、资产依赖与基准报告
└── tests/                    # 自动化测试套件（pytest）
```

---

## 快速开始

### 1. 纯 Python 体验（无需 USD 与 GPU）

```bash
pip install -e .
sillage themes
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# 生成 L1 -> 活态运行 -> 导出同步 L2 快照 -> 规划 L3 分叉
sillage build --theme hospital_clinic --spec-only --out outputs/L1
sillage run --spec outputs/L1 --duration 120 --snapshot-at 60 --out outputs/live
sillage branch --l2 outputs/live/L2_snapshot --l1 outputs/L1 --out outputs/L3
sillage inspect --world outputs/L3
```

### 2. 纯 OpenUSD 五层编译（仅需 CPU）

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q
```

如果已有 GPU PhysX 烘焙好的 `L3` 目录，可直接基于冻结几何重新采样 `L4` 变体：

```bash
sillage branch --from-baked path/to/L3_natural_d7 --l2 path/to/L2_snapshot --l1 path/to/L1_intact --out outputs/L4_eval
```

### 3. NVIDIA Isaac Sim 5.1 完整物理烘焙与 RTX 渲染

环境配置、可选写实资产包接入及六主题复现脚本（`scripts/run_all_themes_isaac.py`，同样支持 `--procedural-only` 零外部资产运行）请参考 [docs/quickstart.md](docs/quickstart.md) 与 [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md)。

---

## 引用

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Persistent Living and Post-Disaster 3D Worlds in OpenUSD},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {0.1.0},
  license      = {Apache-2.0}
}
```

## 开源协议

本项目基于 [Apache-2.0](LICENSE) 协议开源。第三方运行时依赖与可选外部资产包说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
