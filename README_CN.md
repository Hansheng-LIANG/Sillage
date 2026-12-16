<div align="center">

# Sillage：可编辑、高保真、动态多灾种三维物理世界引擎

Hansheng LIANG · 北京理工大学

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-e5e7eb?style=for-the-badge" alt="English"></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/中文-2563eb?style=for-the-badge" alt="中文"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Release-v1.0.0-059669" alt="Release v1.0.0"></a>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/Architecture-OpenUSD_5--Layer-blue" alt="Architecture"></a>
  <a href="docs/quickstart.md"><img src="https://img.shields.io/badge/Quickstart-3--Tier_Guide-teal" alt="Quickstart"></a>
  <a href="docs/benchmark_results.md"><img src="https://img.shields.io/badge/Benchmarks-Full_Suite-green" alt="Benchmarks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-lightgrey" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/fig1-sillage.jpg" alt="Sillage — 多层模块化建筑、多模态建楼、自主活态与多灾种因果演化" width="100%"/>
</p>

> **Sillage v1.0** 是面向具身智能（VLA、EQA 与感知运控）的**可编辑、高保真、动态** OpenUSD 室内世界基础设施：支持程序化蓝图、建筑图纸、自然语言与少量室内照片多模态构建多层建筑，在无机器人条件下运行自主人群与高密度生活痕迹演化，直接从真实日常快照原位分叉出地震/火灾断电/积水/复合灾变与单变量反事实平行分支，并提供稳定的实时运控接口、零仿真离线查询 SDK 与可溯源数据导出器。

---

## 核心能力

多数室内仿真环境是围绕单一任务搭建的静态舞台，灾后仿真也常从零拼凑废墟。**Sillage** 把环境当作一栋先独立运转、持续留痕、再因果演化的完整建筑：每一处坍塌、倾倒家具、烟熏断电、室内积水与低净空钻越空腔，都直接源自这栋楼灾前的真实物理状态。

<p align="center">
  <img src="docs/assets/fig2-lifecycle.jpg" alt="同一栋三层医院建筑从 L1 到 L4 的演化链路" width="100%"/>
</p>

### 1. 多样化多层建筑、生活痕迹与声明式局部编辑（`L1`）
- **6 类非同构多层建筑骨架（1–5F）**：`dual_core_split`（双核分流）、`l_wing`（L 型折翼）、`single_corridor`（单廊）、`u_courtyard`（U 型内院）、`atrium_gallery`（中庭回廊）、`loop_ring`（闭环中岛），打破单走廊同质化（`6/6` 拓扑指纹唯一），配 36 类房间角色、嵌入式照明/柱墩/安全出口/消防栓/配电箱等建筑微构件，以及 6 套主题差异化真铰链门。
- **生活痕迹层与多时段演化**：`apply_life_traces` 与 `generate_multi_timepoint_snapshots` 将房间道具密度提升 **2.10×–2.41×**（0 浮空、0 穿模、0 越界），支持同一栋楼导出 `T0_morning → T1_midday → T2_evening` 多时段物理快照与对象级差分账本。
- **声明式局部编辑（`WorldEditor`）**：支持 10 类原子 Patch 算子（增删移换物、门灯开关、生活痕迹切换、改材质、改房间用途），未改动区域位姿差严格 **`0.0 m`**。

### 2. 多模态输入入口与插件化模型协议
全部多模态输入统一编译至同一套可编辑 `WorldSpec` / `BuildingBlueprint` 与 OpenUSD 五层架构：
- **建筑图纸与户型导入（`cad_json.py`、`floorplan_import.py`）**：纯 Python DXF 解析、多层 JSON、MansionWorld/ProcTHOR 适配器与正交吸附平面图导入（`20/20` 基准全通过）。
- **自然语言建楼与对话式局部编辑（`text_architect.py`）**：支持自然语言生成、多视角 VLM Critic 自动修复闭环与多轮局部修改。
- **少量照片 Semantic Real-to-Sim（`photo_reconstruct.py`）**：1–N 张室内照 → VLM 场景图 → 程序化建筑壳体 → 常规物件检索 + 长尾特色物体调用 Image-to-3D 并通过**物理入库门禁**（`bottom_z = 0.0`、真实尺度、`support_surfaces` 与 `convexHull+boxProxy` 碰撞体）。
- **插件化 Provider（`providers/`）**：统一 `LLMProvider`（自带 `Qwen4Provider`）、`Asset3DProvider`（自带 `Hunyuan3DAssetProvider`）与可选 `GeometryPriorProvider`。

### 3. 无机器人活态世界、多灾种因果演化与反事实分支（`L2 → L3`）
- **无机器人 `SimLife` 与三维空间场（`L2`）**：跨层自主人群经楼梯与电梯活动、门洞排队礼让、推车同步运载与同房资源交接，配合位置绑定 3D 风场、分楼层摩擦、门控烟雾扩散与真实法向眩光。
- **模块化多灾种算子（`worldgen/damage/operators/`）**：
  - **地震与不规则坍塌（`earthquake_irregular`）**：锯齿破口边缘碎块、外露钢筋、倾斜垂落吊顶与线缆、斜板塌落与独立磁盘 USD 复核的低净空俯仰侦查空隙（**0 穿模误报**）。
  - **火灾烟熏与支路隔离断电（`fire_smoke`、`power_outage`）**：门/破口/楼梯井导通的多室烟雾扩散、灼烧熏黑 PBR 贴花、橙红火光、干净 vs 退化双通道 RGB-D 传感器模型，以及按支路隔离的熄灯/应急灯/关联电梯停运（**0 跨支路串扰**）。
  - **准静态室内积水（`flood_water`）**：楼层严格隔离、门槛与门角门控的水位均衡求解（水量误差 `< 1e-6 m³`）、半透明镜面反光水面、退水湿痕、按水深调制的低摩擦与流体阻力场及轻质小件漂浮移位。
  - **复合灾变与连续课程**：`plan_composite_disaster(l2_spec, preset_or_ops, severity=0.0..1.0)`。
- **严格单变量反事实分支（`BranchManager`）**：从同一不可变 `L2` 快照写时复制分叉，实体级确定性随机流覆盖 5 类单变量干预（门开角、局部断电/电梯、L2 移物、灾种/强度、触发时刻）与零仿真 `diff_branches()`。

### 4. 下游实时接口、离线查询 SDK 与通用数据导出器（`L4`）
- **感知运控实时接口（`WorldEnv` & `IsaacLabWorldAdapter`）**：零泄漏 `reset()` / `switch_branch()` / `set_curriculum()`（CPU 50× + GPU 20× 与 4 类灾变分支热切换均 **0 Prim/Stage 泄漏**），开放局部高程与低净空切片、动态摩擦与水深、门/电梯状态、双通道 RGB-D 与接触力真值查询。
- **VLA / EQA 离线 SDK 与数据导出（`queries/offline.py`、`exporters/`）**：纯 CPU 零仿真 `query_object_history()`、`query_reachability()`、`query_visibility()`、`diff_states()`、`diff_branches()`，以及同步双通道 RGB-D HDF5 导出与 **5 类标准 EQA JSONL（100% 证据溯源）**。

---

## 核心实测摘要

完整的 M9–M12 验证指标、独立磁盘 USD 真值审计、3 栋楼 × 5 分支 GPU 多灾种矩阵与可视化总览见 [docs/benchmark_results.md](docs/benchmark_results.md)。

| 验证维度 | 覆盖范围 | 实测核心指标 |
|---|---|---|
| **六主题生命周期与独立 USD 审计** | 6 主题（`L1 → L2 → L3 → L4`，Isaac Sim 5.1） | **6/6 通过**，`0/90` L4 斜板相交，`0/128` L2 物体误差，`0/36` 人物误差，`43/43` 真铰链门，`0.0 mm` 静置漂移 |
| **拓扑多样性与生活痕迹** | 6 类骨架 × 36 类房间角色 | **6/6** 唯一拓扑指纹，道具密度 **2.10×–2.41×**，`0` 悬空/穿模/越界，`WorldEditor` 未改区 **`0.0 m`** |
| **多模态建楼与编辑** | 20 套图纸 + 3 栋实机自然语言/3 轮编辑 + 3 组照片 Real-to-Sim | **20/20** 图纸通过，**9/9** 轮编辑命中，**3/3** Image-to-3D 网格入库（`62k–108k` 顶点，`0.0 mm` PhysX 漂移） |
| **多灾种与反事实对照** | 3 栋楼 × 5 GPU 分支（15 条）+ 16 对单变量反事实 | **15/15** GPU 分支通过，`0` USD 空隙穿模，`0` 越界，`0.0 mm` 漂移，**16/16** 对非受影响房间离散差 **`= 0`** |
| **下游接口与导出契约** | `WorldEnv`（CPU 50× / GPU 20×）+ 3 套预烘焙包 + GPU HDF5/EQA | **0** Prim/Stage 泄漏，`11.68 MB` 双通道 GPU HDF5，**5/5** 类 EQA 证据溯源率 **100%** |

---

## 开发路线图

- [x] 6 类非同构多层骨架、不规则翼区切分、空楼反推与 36 类房间角色
- [x] 生活痕迹层（`T0 / T1 / T2`）、声明式 `WorldEditor` 与三类多模态构建入口（图纸/自然语言/照片 Semantic Real-to-Sim）
- [x] 插件化 `LLMProvider`、`Asset3DProvider`（含物理入库门禁）与 `GeometryPriorProvider`
- [x] 无机器人跨层 `SimLife`、同步 `L2` 快照导出、精准 USD 舞台回退与位置绑定三维空间场
- [x] 多灾种模块化算子（不规则地震+侦查空隙、门控火灾烟雾+支路断电、准静态积水、复合课程）与严格单变量 `BranchManager`
- [x] 稳定感知运控 `WorldEnv` / `IsaacLabWorldAdapter`、离线 VLA/EQA 查询 SDK、HDF5 与 5 类 EQA 导出器、8 个示例脚本及 3 套预烘焙示例包（`v1.0.0`）
- [ ] 多栋建筑街区与室内外连续过渡场景
- [ ] 多机器人灾后搜救公开榜单与大规模预烘焙数据集发布

---

## 目录结构

```text
Sillage/
├── src/sillage/
│   ├── cli.py                # 统一命令行（themes / plan / build / run / branch / inspect）
│   ├── specs/                # WorldSpec / Structure / Scenario / WorldManifest 数据结构
│   ├── providers/            # 插件化 LLMProvider / Asset3DProvider（含物理入库门禁）/ GeometryPriorProvider
│   ├── authoring/            # WorldEditor（10 类补丁算子）与三类多模态导入器（图纸/文本/照片）
│   ├── worldgen/modular/     # 6 类非同构多层骨架、不规则翼区切分与空楼反推
│   ├── worldgen/life_traces.py  # 36 类房间生活痕迹层与 T0/T1/T2 多时段快照生成
│   ├── worldgen/compiler/    # OpenUSD 五层编译器（建筑、家具、照明与碰撞体）
│   ├── worldgen/damage/      # 模块化灾变算子（地震/火灾断电/积水）、PhysX 烘焙与 L4 变体采样
│   ├── worldgen/navigation/  # 3D OBB 净空、低姿侦查空隙提取与开洞禁行拓扑
│   ├── runtime/              # WorldEnv、IsaacLabWorldAdapter、BranchManager、SimLife 与三维空间场
│   ├── queries/              # 实时 Stage 查询与零仿真 OfflineWorldQuery / diff_branches
│   ├── exporters/            # 同步双通道 HDF5 轨迹与 5 类标准 EQA JSONL 导出器
│   ├── verification/         # 独立重开磁盘 USD 真值审计器
│   └── data/                 # 随包分发的桌面承载面先验资源
├── demo_data/                # 预生成医院 L1/L2/L3 清单 + 3 套多阶段多灾种预烘焙示例包（3.1 MB）
├── examples/                 # 8 个可运行示例（01–04 生命周期/本体，05–08 插件与数据导出）
├── scripts/                  # Isaac Sim 六主题全量管线（run_all_themes_isaac.py）
├── docs/                     # 架构说明、快速上手、资产依赖与 M9–M12 基准报告
└── tests/                    # 自动化测试套件（pytest）
```

---

## 快速开始

### 1. 纯 Python 体验（无需 USD 与 GPU）

```bash
pip install -e .
sillage themes
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# 运行插件扩展与下游数据导出示例
python examples/05_custom_llm_provider.py
python examples/06_custom_asset3d_provider.py
python examples/07_custom_disaster_operator.py
python examples/08_downstream_vla_eqa_exporter.py
```

### 2. 纯 OpenUSD 五层编译与全量离线测试（仅需 CPU）

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q
```

### 3. NVIDIA Isaac Sim 5.1 完整物理烘焙、多灾种分支与 RTX 渲染

环境配置、可选写实资产包接入与六主题复现脚本（`scripts/run_all_themes_isaac.py`，同样支持 `--procedural-only` 零外部资产运行）请参考 [docs/quickstart.md](docs/quickstart.md) 与 [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md)。

---

## 引用

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Editable Living and Multi-Disaster 3D Worlds in OpenUSD},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {1.0.0},
  license      = {Apache-2.0}
}
```

## 开源协议

本项目基于 [Apache-2.0](LICENSE) 协议开源。第三方运行时依赖与可选外部资产包说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
