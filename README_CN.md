<div align="center">

# Sillage：基于 Code-as-World 的活态与多灾种 OpenUSD 三维世界基础设施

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
  <img src="docs/assets/fig1-sillage.jpg" alt="Sillage — 多层建筑拓扑、20 层摩天大楼流式加载、4 层级玻璃隔断室内、自主 SimLife 活态先验、Voronoi 钢筋破损、火灾烟雾与热红外耦合及走廊积水" width="100%"/>
</p>

> ***Sillage*** *（法语 `/si.jaʒ/`：行过之后留在空间里的尾迹与余韵）*——既指代日常人类活动在建筑中留下的持久物理痕迹，也指代灾变发生后废墟中依然可追溯的灾前建筑先验。
>
> **Sillage** 是一套基于 **Code-as-World** 思想构建的 OpenUSD 仿真与数据基础设施，致力于在保持物理与视觉保真度的前提下，批量生产可编辑、动态演化且可溯源的三维室内环境与配对数据，支撑 VLA、EQA 与感知运控等具身智能研究的规模化扩展（scale-up）。

---

## 🎯 问题背景与 Code-as-World 思路

面向具身智能的规模化训练与评测，业内长期面临一个共同的结构性瓶颈——**如何同时兼顾环境的物理保真度与批量生产能力**，具体体现在三处普遍存在的割裂：

1. **保真度与规模化的权衡**：人工精细制作的三维场景具有较高的视觉与物理真实感，但难以低成本复制、局部改写或纵向扩展至多层与高层建筑；传统程序化生成虽然容易铺量，却往往停留在静态单层布局，室内陈设稀疏且缺少真实垂直交通拓扑。
2. **灾前历史先验的缺失与静态资产割裂**：大多数室内仿真环境在没有机器人交互时处于完全静止状态，灾后测试环境也多通过独立拼凑碎石堆构建。但事实上，**灾前的历史先验——包括建筑拓扑、房间语义、门扇开合状态、家具布置与日常人类活动痕迹——本身就是灾后定位、遮挡下搜救与因果推理极其宝贵的信息**；缺少一栋持续运转的灾前建筑作为物理基础，既会丢失这部分关键先验，也难以构造严格的单变量反事实对照实验。
3. **环境资产与下游数据管线的割裂**：多模态场景搭建、自主人群仿真、在线感知运控训练与离线 VLA/EQA 数据采集常依赖各自独立的数据表示，同一物理世界难以在不同下游任务间复用与统一校验。

**Sillage 采用 Code-as-World 的方式应对这一问题**：不再把三维场景当作不可拆解的静态网格，而是将整栋建筑的多层乃至 20 层摩天大楼结构、4 层级生活陈设、无机器人人群活动、三维空间物理场、级联多灾种演化算子与真值标注，全部表达为**强类型、可组合、可版本化的程序规约**（`WorldSpec`），并确定性地编译为**无损五层 OpenUSD 舞台**（高层建筑按楼层 Payload 流式按需加载）。由此，环境与数据的批量生产可以共享同一套受控链路：支持多模态统一建楼与未改区域零漂移编辑，支持无机器人活态演化与精准回滚快照，支持原位分叉物理耦合的多灾种或单变量反事实分支，通过独立重开磁盘 USD 审计把控批量产出质量，并直接输出给实时运控训练与离线 VLA/EQA 数据导出管线。

<p align="center">
  <img src="docs/assets/fig2-architecture.png" alt="Sillage Code-as-World 因果生命周期架构图（从 L1 程序化世界、L2 自主活态、L3 耦合多灾种到 L4 具身规模化）" width="100%"/>
</p>

---

## 📰 最新动态

- **[2026-12]** **Sillage v1.0.0 统一开源发布** — 整合完整 Code-as-World 技术栈：6 类非同构多层建筑骨架、**20 层综合体摩天大楼与 OpenUSD `[k-1..k+1]` 楼层流式加载**、**4 层级高密度室内陈设与透明玻璃隔断**、多模态建楼（图纸 / 自然语言 / 少量照片）、**级联多灾种因果 DAG**（Voronoi 钢筋破损、火灾-烟雾-热红外-喷淋-断电耦合、积水浮力、主动疏散与门控三维声场）、单变量反事实 `BranchManager`、实时 `WorldEnv` / `IsaacLabWorldAdapter`、离线查询与 HDF5/EQA 导出器、10 个可运行示例与 3 套预烘焙示例包。
- **[2026-12]** **纯 CPU 零门槛体验与导出** — 无需 GPU，纯 Python 即可直接检视随仓附带的医院 `L1 → L2 → L3` 演化世界、规划 20 层摩天大楼并运行级联火/水/声学动力学与 5 类 100% 证据可溯源 EQA 导出，见[快速开始](#-快速开始)。

## 🚀 发布路线图

- [x] 6 类非同构多层骨架、4 层级玻璃隔断室内与零漂移 `WorldEditor` — [架构说明](docs/architecture.md)
- [x] 20 层退台综合体摩天大楼与 OpenUSD `[k-1..k+1]` 活动楼层流式加载 — [`examples/09`](examples/09_skyscraper_streaming.py)
- [x] 多模态建楼（CAD/JSON、空壳逆向语义、自然语言 + VLM Critic、少量照片 Real-to-Sim + 物理入库门禁） — [`examples/01`](examples/01_empty_shell_to_usd.py) · [`05`](examples/05_custom_llm_provider.py) · [`06`](examples/06_custom_asset3d_provider.py)
- [x] 无机器人跨层 `SimLife` 人群、生活熵演化（`T0 → T2`）与统一三维空间物理场 — [`examples/02`](examples/02_simlife_and_l2_snapshot.py)
- [x] 级联多灾种 DAG（Voronoi 钢筋、火灾+烟雾+热红外+断电、积水浮力、疏散与三维声学）与 5 轴反事实 `BranchManager` — [`examples/03`](examples/03_snapshot_branch_and_lifecycle_diff.py) · [`07`](examples/07_custom_disaster_operator.py) · [`10`](examples/10_cascading_fire_flood_dag.py)
- [x] 零泄漏 `WorldEnv` / `IsaacLabWorldAdapter`、无损回放、离线 SDK 与 HDF5/EQA 导出器 — [`examples/04`](examples/04_custom_embodiment_and_hdf5.py) · [`08`](examples/08_downstream_vla_eqa_exporter.py)
- [x] 3 套多阶段多灾种预烘焙示例包（`3.3 MB`） — [`demo_data/`](demo_data/)
- [ ] 多栋建筑街区与室内外连续过渡场景
- [ ] 多机器人灾后搜救公开榜单与大规模预烘焙世界数据集发布

---

## ✨ 核心能力

### 🏗️ 1. 程序化建筑、4 层级室内陈设与摩天大楼流式加载（`L1`）
- **非同构多层拓扑、任意斜角多边形与纵向扩展**：内置 6 类非同构多层骨架（`dual_core_split`、`l_wing`、`single_corridor`、`u_courtyard`、`atrium_gallery`、`loop_ring`）与 36 类领域房间角色；原生支持**任意非正交/切角/凹多边形室内房间**（耳切三角化楼板、任意倾角墙体与玻璃隔断、连续偏航角斜墙真 PhysX `RevoluteJoint` 铰链门、任意斜墙 CAD/JSON 导入）；同时支持生成最高 60 层的退台综合体摩天大楼（默认 **20 层、`73.5 m`**，商业裙房 → 避难设备层 → 玻璃幕墙办公 → 顶层酒店套房，138 房间、1,303+ 物件、双电梯组与双 U 型楼梯核）。
- **恒定显存的 OpenUSD 流式加载**：`compile_streaming_tower` 与 `ActiveFloorStreamer` 以 `Usd.Stage.LoadNone` 打开高层舞台，随机器人经楼梯或电梯切换楼层动态仅加载 `[k-1, k, k+1]` 相邻 3 层 Payload（20 层中常驻 `≤ 3` 层，实测 GPU 显存恒定在 `6.06–6.73 GB`）。
- **4 层级生活室内与多模态统一建楼**：程序化蓝图、DXF/JSON/栅格户型图、空壳逆向语义规划、自然语言指令（配 VLM Critic）及少量室内照片（经插件化 `LLMProvider` / `Asset3DProvider` 与**物理入库门禁**校验）均编译至同一份 `WorldSpec`。4 层级室内陈设（每功能房 `≥ 14` 件物件）结合铝合金透明玻璃隔断、40 套 PBR 材质与分时段光照，支持未改区域漂移严格为 `0.0 m` 的局部编辑（`WorldEditor`）。

### 🚶 2. 无机器人自主活态世界与灾前历史先验（`L2`）
在没有机器人介入的条件下，跨层 `SimLife` 人群经楼梯、真铰链门与电梯自主活动，完成门洞排队、推车运载并留下楼层绑定的物理痕迹，叠加可配置的生活熵演化（`aging_days`、`entropy_level`、`T0 → T2` 凌乱度）。这些状态与四类位置绑定的三维空间物理场（3D AABB 风场、分楼层表面摩擦、门控烟雾扩散、真实窗向眩光）直接耦合，并可冻结为支持精准回滚的 `L2` 物理快照——将完整的灾前空间结构、物品位置与人物活动先验保留为灾后推理的真值基础。

<p align="center">
  <img src="docs/assets/fig3-scale-and-living.jpg" alt="6 类非同构多层建筑拓扑、20 层摩天大楼与 OpenUSD 活动楼层流式加载、4 层级玻璃隔断室内与门控 SimLife 烟雾耦合" width="100%"/>
</p>

### 🌋 3. 物理耦合的多灾种因果链与单变量反事实分叉（`L3`）
从任意不可变 `L2` 快照出发，`BranchManager` 通过写时复制与实体级确定性随机流（`BLAKE2b`）原位分叉平行世界（灾前零物体重定位）。不同于互不关联的特效堆叠，`CascadingHazardDAG` 与模块化 PhysX 算子沿显式物理因果链组织多灾种演化：
- **不规则结构破损、倾斜倒塌梁、随机坍塌采样与可爬行空隙**：Voronoi 混凝土楼板/任意斜墙破口及外露钢筋、倾斜跨空钢梁（`fallen_beam`）与多房间随机坍塌采样器（`sample_random_collapse_plan`）使上层家具与碎块在重力下直接坠落至完好的下层房间，形成经独立磁盘 USD 审计的三维 OBB 低净空爬行空隙（`0` 穿模）、打开跨层通道，并在运行时调度主震与余震冲量事件。
- **火灾、浮力烟羽、热红外与支路断电的强耦合**：双区室火灾放热率（HRR）同步驱动墙面/地面碳化烟熏、受门扇开角门控的浮力烟雾分层（`0°` 封堵 vs `75°` 走廊蔓延）、`68 °C` 自动喷淋启动（伴生湿滑积水）、支路隔离断电与耦合电梯停运，并提供与 RGB 像素对齐的**穿透浓烟长波热红外（LWIR `8–14 μm`）**及干净 vs 退化双通道 RGB-D 观测。
- **楼层隔离水文、跨房异形水洼、跨层下泄与阿基米德浮力**：基于真实房间多边形的体积守恒浅水漫延算子（并支持 `SpatialFieldSpec.polygon_xy` 自由曲边跨房间积水区域）受房间门槛与结构破口/楼梯间控制（可跨层下泄），叠加湿滑摩擦并逐件计算阿基米德浮力与阻力（轻质椅具浮起，重型设施沉底）。
- **主动疏散重规划与门控三维声场**：场内人员在火、水及封堵核条件下动态重规划撤离路径；被困人员自动转入就地避险并持续发出受门扇开角门控的三维求救声场（开门 vs 关门形成 `+15 dB` 声压衰减差）。
- **5 轴单变量反事实干预**：支持沿门开角、支路/电梯断电、L2 移物、灾种/强度与触发时刻 5 个轴构造严格单变量对照实验，保证非受影响房间离散差严格为 `0`。

<p align="center">
  <img src="docs/assets/fig4-causal-disasters.jpg" alt="Voronoi 钢筋楼板破损与跨层坠落溯源、火灾与上升浓烟耦合及像素对齐长波热红外、楼层隔离走廊积水与级联因果链" width="100%"/>
</p>

### 🤖 4. 面向规模化的下游实时接口与离线数据生产（`L4`）
同一份经独立磁盘 USD 审计的世界可同时服务在线策略训练与离线多模态数据集批量生产：
- **本体无关的实时控制接口**：`WorldEnv` 与 `IsaacLabWorldAdapter` 支持热切换多种本体（`Lynx S10` 四足、差速轮式、6-DoF 自由相机），提供零泄漏 `reset()`、`switch_branch()`、`set_curriculum()` 与全精度无损逐帧回放，实时暴露局部高程/净空切片、统一地面摩擦与水深、门/电梯状态（含流式高层楼层子树）、接触力以及干净 vs 退化双通道 RGB-D 与热红外传感。
- **零仿真离线查询与数据导出**：纯 Python `OfflineWorldQuery` 无需启动仿真器即可执行对象历史溯源、可达性/可见性查询及生命周期/反事实差分，配套同步双通道 RGB-D HDF5 轨迹导出、5 类 100% 证据可溯源 EQA JSONL 批量生成与冻结 JSON Schema 导出（`sillage schema export`）。

---

## 📁 目录结构

```text
src/sillage/
  specs/          强类型 WorldSpec / Structure / Scenario / WorldManifest 数据契约
  worldgen/       6 类骨架、20 层摩天大楼、4 层级室内、OpenUSD 与流式编译器、Voronoi/DAG 灾变算子
  authoring/      声明式局部编辑器 WorldEditor（10 类补丁算子）与图纸/文本/照片/空壳导入器
  providers/      插件化 LLMProvider、Asset3DProvider（含物理入库门禁）与 GeometryPriorProvider
  runtime/        WorldEnv、IsaacLabWorldAdapter、BranchManager、SimLife、生活熵、火/水/声学/疏散引擎
  queries/        实时 Stage 查询与零仿真 OfflineWorldQuery / diff_branches
  exporters/      同步双通道 HDF5 轨迹与 5 类标准 EQA JSONL 导出器
  verification/   独立重开磁盘 USD 真值审计器
demo_data/        随仓附带医院 L1/L2/L3 清单 + 3 套多灾种预烘焙示例包（3.3 MB）
examples/         10 个可运行示例脚本（01–04 生命周期/本体 · 05–08 插件/导出 · 09–10 摩天大楼/级联灾变）
schemas/v1.0/     6 份冻结 v1.0 JSON Schema 契约（WorldSpec / WorldManifest / Structure / Disturbance / SpatialField / Actor）
scripts/          资产下载器、统一索引构建与 Isaac Sim 六主题全量管线
tests/            198 项 Tier 0/1 单元、契约与回归测试（pytest）
docs/             架构文档、分级快速上手、资产依赖说明与全量基准评测报告
```

全部构建与演化入口统一由一条命令行贯穿三档硬件环境：

```bash
sillage {themes | plan | build | run | branch | inspect | schema}
```

---

## 🏃 快速开始

**1. 硬件档位与安装**

| 硬件档位 | 运行依赖 | 安装方式 | 可用能力 |
|---|---|---|---|
| **Tier 0** | Python 3.10+（纯 CPU） | `pip install -e .` | 6 主题与 20 层摩天大楼规划、离线 SimLife/生活熵、级联火/水/疏散/声学动力学、反事实差分、EQA/HDF5 导出 |
| **Tier 1** | Python + `usd-core`（纯 CPU） | `pip install -e ".[dev]"` | 涵盖 Tier 0 + 五层 OpenUSD 与流式高层编译（`--procedural-only`）及全量 `pytest` 测试 |
| **Tier 2** | Linux GPU + NVIDIA Isaac Sim 5.1 | 见 [docs/quickstart.md](docs/quickstart.md) | 全量 GPU PhysX 沉降、多灾种物理烘焙、`omni.anim.people` 骨骼人群与 RTX 渲染 |

```bash
git clone https://github.com/Hansheng-LIANG/Sillage.git
cd Sillage
pip install -e ".[dev]"   # 纯 Python Tier 0 体验可仅运行 `pip install -e .`
```

<a id="assets"></a>
**2. 内置示例包、可选资产与模型服务** — 全部 Tier 0/1 流程以及 Tier 2 `--procedural-only` 模式均**无需下载外部资产即可运行**：

| 组成部分 | 适用场景 | 获取方式 |
|---|---|---|
| `demo_data/L1_intact..L3_natural_d7` 与 `demo_data/bundles/` | Tier 0/1 零仿真即时查询、反事实差分与 EQA 演示 | 随仓内置（`3.3 MB`） |
| 内置程序化几何与 40-PBR 规范（`--procedural-only`） | Tier 1 OpenUSD/流式高层编译与 Tier 2 零外部资产物理运行 | 随仓内置（零下载） |
| PolyHaven PBR / GRScenes-100 / NVIDIA Isaac 资产包 / OpenVDB | Tier 2 写实家具网格、MDL 材质、火烟体积资产与骨骼动画人物 | 可选 — 见[资产与依赖指南](docs/assets_and_dependencies.md) |
| `LLMProvider`（内置 `Qwen4Provider` / 兼容 OpenAI 协议） | 自然语言建楼、多视角 VLM Critic 与照片场景图解析 | 可选插件（`providers/`） |
| `Asset3DProvider`（内置 `Hunyuan3DAssetProvider`） | 长尾物体 Image-to-3D 生成并经物理入库门禁校验 | 可选插件（`providers/`） |

**3. 核心工作流** — 按研究任务选择入口：

```bash
# a) 零仿真即时检查与三阶段因果差分（纯 CPU，约 2 秒）
sillage themes
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# b) 编译 4 层级高密度建筑或 20 层流式摩天大楼至 OpenUSD
sillage build --theme hospital_clinic --dressing rich --procedural-only --out outputs/hosp_L1
sillage build --theme skyscraper_mixed --floors 20 --streaming --dressing rich --procedural-only --out outputs/tower_20f
python examples/01_empty_shell_to_usd.py
python examples/09_skyscraper_streaming.py

# c) 运行无机器人活态演化（L2）并分叉级联多灾种 / 单变量反事实分支（L3）
sillage run --spec outputs/hosp_L1 --duration 120 --snapshot-at 60 --entropy afternoon_cluttered --procedural-only --out outputs/hosp_live
sillage branch --l2 outputs/hosp_live/L2_snapshot --l1 outputs/hosp_L1 --hazards earthquake,fire,flood --procedural-only --out outputs/hosp_L3
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/10_cascading_fire_flood_dag.py

# d) 自定义多模态 Provider、WorldEnv 实时接口、双通道 HDF5 / EQA 导出与冻结 Schema
python examples/04_custom_embodiment_and_hdf5.py
python examples/05_custom_llm_provider.py
python examples/06_custom_asset3d_provider.py
python examples/07_custom_disaster_operator.py
python examples/08_downstream_vla_eqa_exporter.py
sillage schema export --out outputs/schemas
pytest -q
```

**Tier 2 GPU（NVIDIA Isaac Sim 5.1）** 运行六主题 PhysX 沉降、`omni.anim.people` 与 RTX 渲染：

```bash
"${ISAAC_SIM_PATH}/python.sh" scripts/run_all_themes_isaac.py --stage build_all --procedural-only --out outputs/tier2
```

完整环境配置、可选写实资产索引重建与逐主题验收阶段说明请见 [docs/quickstart.md](docs/quickstart.md) 与 [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md)。

**4. 世界产物结构与纯 Python 离线查询** — 每个编译完成的世界在磁盘上均遵循统一的无损五层 OpenUSD 契约（高层开启 `--streaming` 时自动生成 `00_tower_shell_proxy.usd`、`00_tower_vertical_cores.usd`、`tower_streaming_index.json` 与按层拆分的 `floors/floor_XX/floor_XX.usda` Payload，并通过文件级 `.sillage_managed.json` 保护覆盖安全）：

```text
outputs/hosp_L1/
  world.usda                  无损 SubLayer / Payload 根舞台
  01_architecture.usd         楼板、开洞墙体、玻璃隔断、真铰链门、楼梯与电梯
  02_interactive_props.usd    物理归一化家具与 4 层级生活痕迹物件
  03_dynamic_actors.usd       SimLife 人物资产与路径点元数据
  04_disturbance_env.usda     HDRI、照明支路、应急灯、碳化烟熏与烟雾体素
  05_physics_overrides.usda   低摩擦湿滑补丁、积水阻力与空间场元数据
  source_spec.yaml            强类型 WorldSpec（同步写出 world_spec.yaml，纯 Python 可直接读取）
  world_manifest.json         精确三维物体真值、拓扑指纹与审计哈希
```

无需启动仿真器，纯 Python 即可直接对任意已编译世界或预烘焙示例包执行离线查询与演化差分：

```python
from sillage.queries.offline import OfflineWorldQuery, diff_lifecycle

q = OfflineWorldQuery("demo_data/L3_natural_d7")
print(q.summary_3d()["num_floors"], q.void_pockets()["void_cells"])

diff = diff_lifecycle("demo_data/L1_intact", "demo_data/L2_snapshot", "demo_data/L3_natural_d7")
print(diff["L1_to_L2_changed_count"], diff["L2_to_L3_changed_count"], diff["cross_floor_falls_count"])
```

---

## 📊 验证与基准摘要

批量生产的质量门禁由 NVIDIA Isaac Sim 5.1 下的独立重开磁盘 USD 真值审计与 CPU CI 回归套件共同保证。完整逐主题指标、隔离对照与画廊见 [docs/benchmark_results.md](docs/benchmark_results.md)。

| 验证维度 | 评测范围 | 实测结果 |
|---|---|---|
| **六主题生命周期与磁盘 USD 审计** | 6 主题（`L1 → L2 → L3 → L4`，Isaac Sim 5.1） | **6/6 通过**，`0/90` L4 斜板相交，`0/128` L2 物体误差，`0/36` 人物误差，`43/43` 真铰链门，`0.0 mm` 静置漂移 |
| **骨架多样性、4 层级室内与高层流式** | 6 骨架 × 36 角色 + 20 层退台塔楼 + `WorldEditor` | **6/6** 非同构拓扑图，室内密度提升 **2.1×–3.3×**（`≥ 14` 件/房），**20 层**（`73.5 m`，138 房）流式常驻 `≤ 3/20` 层显存恒定 **`6.06–6.73 GB`**，未改区域漂移 **`0.0 m`** |
| **多模态建楼与物理入库门禁** | 20 套图纸 + 3 栋自然语言/多轮编辑 + 3 组照片重建 | **20/20** 图纸通过，**9/9** 轮编辑命中，**3/3** Image-to-3D 资产过物理门禁入库（`0.0 mm` PhysX 漂移） |
| **级联多灾种与反事实隔离** | 15 条 GPU 灾变分支 + 16 对单变量反事实 + Voronoi/热/水/疏散/声学 | **15/15** GPU 分支通过，`0` USD 空隙穿模，`0` 越界，**16/16** 对非受影响房间离散差 **`= 0`**，门控声场对比 **`+15 dB`**，水量严格守恒 |
| **运行时零泄漏、斜角内核与数据导出契约** | `WorldEnv`（CPU 50× / GPU 20×）+ GPU HDF5 & 5 类 EQA + 精确 2D 布尔/15 轴墙体与碎块 SAT/加固版 V1–V8 GPU 实测 + Tier-0 无 `pxr` 基础包 | **0** Prim/Stage 泄漏，**5/5** 类 EQA 证据溯源率 **100%**，斜墙真铰链门几何转角 `-0.00° → 59.98°`（固定 `29/29` 刚体名单逐帧稳态与瞬态漂移均 `0.0 mm`），**Tier-0 无 `pxr` wheel**、**10/10** 示例、**6/6** 冻结 v1.0 Schema 与 **`198` 项回归套件全通（0 失败）** |

---

## 🙏 致谢

Sillage 的设计与实现受益于具身智能、程序化场景生成与三维图形学社区的多项开源工作与思想启发：

- **相关研究启发**：感谢 **ProcTHOR**、**MANSION**、**SimLife**、**RubbleSim** 与 **DisasterWorld** 等工作在程序化室内布局、多层建筑建模、活态环境演化与灾后搜救基准上的探索与启发。
- **开源框架、模型与资产**：诚挚致谢 **Pixar OpenUSD**、**NVIDIA Isaac Sim & Isaac Lab**（含 PhysX 与 `omni.anim.people`）、**Qwen**（可选 `LLMProvider` / VLM Critic 后端）、**Tencent Hunyuan3D 2.0**（可选 `Asset3DProvider` Image-to-3D 后端）、**GRScenes-100**、**PolyHaven**（CC0 PBR 材质与 HDRI）以及 **OpenVDB**。

## 📬 联系与贡献

学术合作与交流请联系 **hansheng.liang@bit.edu.cn**。欢迎提交 Pull Request 与自定义扩展插件（`LLMProvider`、`Asset3DProvider`、`DisasterOperator`、`EmbodimentAdapter`），详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 📝 引用

如果 Sillage 对你的研究工作有所帮助，欢迎引用：

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Code-as-World OpenUSD Infrastructure for Living and Multi-Disaster 3D Environments},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/Hansheng-LIANG/Sillage},
  license      = {Apache-2.0}
}
```

## 📄 开源协议

本项目基于 [Apache-2.0](LICENSE) 协议开源。可选第三方仿真器、外部资产包与模型服务均遵循各自独立协议，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
