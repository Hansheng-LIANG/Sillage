<div align="center">

# Sillage

### 面向具身智能的活态多层 OpenUSD 世界与因果灾前/灾后数据基础设施

*在机器人到来之前就已自主运转，在灾变降临之后仍保留完整因果先验的物理世界基座。*

[![Version](https://img.shields.io/badge/Release-v0.2.0-EC4899.svg)](#v020-核心升级亮点)
[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-10B981.svg)](pyproject.toml)
[![OpenUSD](https://img.shields.io/badge/Scene_Format-OpenUSD_5--Layer_%2B_Streaming-EA580C.svg)](docs/architecture.md)
[![Scale](https://img.shields.io/badge/Scale-6_大主题_%2B_20_层摩天大楼-7C3AED.svg)](#3-迈向-20-层混合用途摩天大楼与-openusd-活跃楼层流式加载)

[English README](README.md) · [系统架构](docs/architecture.md) · [三档复现手册](docs/quickstart.md) · [6 主题实测汇总](docs/benchmark_results.md) · [外部依赖与协议](docs/assets_and_dependencies.md)

</div>

<p align="center">
  <img src="docs/assets/hero_banner.jpg" alt="Sillage L1 到 L4 完整演化生命周期" width="100%"/>
</p>

> **Sillage**（法语 `/si.jaʒ/`：空间中留存的余痕与尾迹）——既指行人在建筑内长期日常活动留下的真实物理痕迹（门开角、推车位移、桌面物件、湿滑水渍），也指灾前活态建筑先验在废墟拓扑中延续留存的因果余痕。

### `v0.2.0` 核心升级亮点

- **四层生活细节精装、40 套 PBR 材质与透明玻璃隔断**：室内物件密度整体跃升 **`2.55×–2.78×`**（单功能房间 `17.5–23.8` 件），新增地毯、窗帘、盆栽绿植、墙面海报/白板、铝合金框透明走廊玻璃隔断（每栋 `14–24` 扇）、昼夜时辰光照与 **Fast-Forward Living Entropy** 昼夜自然做旧引擎（秒级生成真实生活凌乱痕迹）。
- **20 层混合用途退台摩天大楼与 OpenUSD 活跃楼层流式加载**：建筑高度扩展至 **60 层上限**，实测贯通 **20 层 / 73.5 m / 138 房间 / 1,329 物件** 混合塔楼（3 层石材商业裙楼 → 避难设备层 → 蓝玻办公主塔 → 退台古铜酒店皇冠，配双电梯井群与双 U 型消防楼梯）。通过逐层 OpenUSD `Usd.Payload` 滑动窗口流式加载（`[k-1..k+1]`），单张 RTX 4090 上任意楼层切换仅驻留 **`<= 3/20` 层**，进程显存稳定在 **`6.06–6.73 GB`**。
- **多灾种级联因果演化（Voronoi 碎裂 + 钢筋 · 火灾/热红外 · 洪水/浮力 · 应急疏散与 3D 声学）**：纯 Python 2D Voronoi 楼板碎裂生成 3D 棱柱 `convexHull` 碎块与外露锈蚀钢筋（`0` 挪位、`0.0 mm` 烘焙后漂移、恢复 `105` 个 OBB 爬行空隙）；`CascadingHazardDAG` 编排 `地震 → 火灾 → 洪水` 级联演化；`FireThermalEngine` 实现门开角门控双区火灾（`532.6 °C`、`68 °C` 喷淋触发、墙体累计烟熏 `soot=1.0`）与穿透浓烟识别 `36.8 °C` 幸存者的物理 **LWIR 热红外相机**；`FloodHydroEngine` 实现 **`0.000 m³` 严格体积守恒**的 2.5D 浅水蔓延与真实 **PhysX 阿基米德浮力**（家具上浮 `0.685 m`、随流漂移 `1.079 m`）；叠加危险感知 Dijkstra 疏散重规划与门控 3D 声学传播（开门/关门声压差 **`+15.0 dB`**）。

---

## 1. 宏大愿景与第一性原理核心思想

今天的具身智能与机器人仿真体系，大多仍在批量制造**“一次性片场”**：围绕某一台机器人、某一个 benchmark 静态摆拍出的单层房间——机器人不进场时世界彻底静止；而所谓灾后场景则多是手工或随机撒出的废墟堆，与灾前建筑毫无物理渊源。

**Sillage** 从截然不同的第一性原理出发：**仿真数据基础设施应当首先是一个独立存在、持续运转、自然演化的物理世界——它不隶属于任何特定机器人本体，也不绑定任何单一评测任务。**

为了实现这一目标，整个框架正面攻坚并打通了**两大核心关键难点**：

### 核心思想一 · 如何可扩展、不重复地构造接近真实的“活态”环境？

真实世界之所以丰富、自洽且不重复，不是靠手工硬写模板，而是源自**“自底向上空间拼接 × 自顶向下功能反推 × 独立活态运转 × 空间本征扰动”**四步严谨推导：

1. **自底向上的模块化空间拼接（`房间 → 翼区 → 楼层 → 整栋建筑`）**
   从最小物理空间单元出发，先构造不含语义预设的**空楼几何壳体**（占地尺度、多层堆叠、层高、通廊、采光外墙、剪刀/U 型楼梯、电梯核、跨层开放中庭），并在翼区内执行不规则多边形咬合切分（L 形/阶梯形非矩形房间）与三层拓扑验证——天然消除“千楼一面”的克隆感。
2. **自顶向下的功能与风格反推（`空楼几何 → 建筑功能与风格 → 各层分区 → 逐房间家具组与微杂物`）**
   不强行把通用资产塞进任意方块，而是根据空楼的真实几何条件**反推**这栋楼最合理的功能与建筑风格（综合医院、办公科研、无电梯宿舍、4.2 m 挑高仓储、三层挑空中庭商业体、高端酒店），再逐层反推每层应包含的功能分区，最后落到每个房间应包含的家具组（覆盖 **36 套房间角色配方**、面积 `> 28 m²` 大房间互补次家具组与桌面承载面统计先验）——同时无缝复用高保真静态/动态与整洁/杂乱资产填充能力。
3. **与下游任务/机器人完全解耦的自主活态主体（`SimLife`）**
   在静态建筑中注入差异化的长期自主行人，每位行人拥有独立角色、作息与跨楼层目标（自主乘电梯、走楼梯、争抢共享资源），在**没有任何机器人进场**的情况下持续改变门扇开角、推车停放位置、桌面物件、房间灯光与地面水渍。
4. **以空间位置为单元的统一 3D 扰动场**
   烟雾扩散、门洞侧风、地面湿滑摩擦、窗面逆光眩光不是绑在机器人相机或脚本事件上的外挂特效，而是**直接附着于三维物理空间的本征环境属性**——任何机器人或传感器经过该空间单元，都会受到一致的物理与光学影响。

### 核心思想二 · 如何构造真正具备因果关系的灾后环境？

> 灾后环境虽然断壁残垣、杂乱无章，**但它绝非随机噪声**——每一张倒扣的办公桌、每一段被封死的楼梯间、每一块斜压出可爬行缝隙的楼板，都严格源自“灾前那栋正在运行的良好建筑”在 `t` 时刻的物理塌落。

Sillage 摒弃从零捏造废墟的做法，以统一的 **OpenUSD 5 层组合 + PhysX** 为基座，将“活态日常世界”与“因果灾后世界”贯通为一条完整的 **`L1 → L2 → L3 → L4` 四阶段演化链**：

```mermaid
flowchart LR
    Shell["空楼几何壳体\n房间 → 翼区 → 楼层 → 整栋楼"] -->|"自顶向下空楼反推\n+ 不规则翼区咬合分房"| L1["L1 · 完好 5 层 OpenUSD\n6 大主题 · 36 房间角色"]
    L1 -->|"无机器人 SimLife +\n位置单元 3D 空间扰动场"| L2["L2 · 活态运行快照(t)\n0.0 m 精准恢复 + L1→L2 账本"]
    L2 -->|"从 L2 快照原地分叉\n0 挪位自然 D7 + 4 批 PhysX"| L3["L3 · 因果灾后世界\n0.0 mm 静置漂移 + OBB 爬行空隙"]
    L3 -->|"冻结几何多变体\n+ 零仿真离线溯源"| L4["L4 · 多任务评测变体\n连续 L2 人员 + N 组幸存者"]
```

- **完整保留灾前活态先验**：建筑结构、上层家具荷载，乃至灾变前几分钟刚被行人推走的推车、推开的房门，都原封不动进入灾变初始条件。
- **拒绝“挪物体到洞口”的假演示（`relocated = 0`）**：自动在真实承载家具的楼板区域开设自然破洞，并分 `0..3` 四批时序释放 PhysX 刚体沉降，烘焙后 30s 静置漂移 **`0.0 mm`**。
- **真实废墟可爬行空隙拓扑**：采用 3D OBB 竖向切片精确恢复斜板与倾倒家具下方的真实可爬行空隙（修正朴素 AABB 抹平空隙的失真）。
- **零仿真器离线因果溯源**：无需启动 GPU 仿真器，直接通过 `diff_lifecycle(L1, L2, L3)` 查询每一个物体经历“日常移位 → 灾变砸落”的完整对象级对应关系。

### 与主流代表工作的定位对比

Sillage 吸收并融合了程序化室内生成、大规模多层建筑、长期人类生活模拟与物理废墟沉降的前沿思路，填补了**“全楼活态演化 × 室内物体级灾前灾后因果闭环”**的空白：

| 相关工作 | 已有核心能力 | Sillage 突出并打通的独特方向 |
|---|---|---|
| **ProcTHOR** | 大规模程序化室内单层环境生成 | **多层模块化建筑**（不规则翼区、楼梯/电梯/中庭核）及**建筑生成后的持续时间演化** |
| **MANSION** *(CVPR 2026)* | 多层建筑、功能分区、楼梯和电梯，千栋级规模 | **空楼几何反推** + **建筑生成后的独立活态运行与因果状态演化**（OpenUSD 5 层解耦） |
| **SimLife** | 长时间人类生活与行为规律模拟 | **跨 6 类建筑复用的多层自主行人体系**，并与**以空间位置为单元的 3D 扰动场物理耦合** |
| **RubbleSim** | 物理驱动的废墟堆积与内部空隙生成 | **灾前活态建筑先验**与**对象级 `L1 → L2 → L3` 因果对应关系**（拒绝脱离建筑先验的随机废墟） |
| **DisasterWorld** | 程序化灾害环境、物理沉降与多机器人搜救 | **室内物体级灾前后精准配对**、**快照分叉受控演化**、连续 L2 人员与冻结几何 L4 多变体 |

---

## 2. 全楼尺度模块化与 6 大鲜明世界

Sillage 构建的不是孤立的“单间盒子”或千篇一律的空走廊，而是覆盖 **6 种截然不同的建筑拓扑轮廓**（T 型翼区、L 型转角、合院中庭、线性单廊货运厅、三层挑空环廊中庭、不规则咬合塔楼）× **6 大功能主题** × **36 类领域房间角色**的完整多层建筑系统。

### 宏观整楼 · HM3D 同款 45° 悬浮等轴测整楼剖视（6 主题 × 6 种建筑轮廓）

<p align="center">
  <img src="docs/assets/six_themes_hm3d.jpg" alt="HM3D 风格 6 大主题 6 种拓扑整楼等轴测剖视" width="100%"/>
</p>

### 建筑构造 · 不规则翼区咬合切分与空楼反推多层平面蓝图

<p align="center">
  <img src="docs/assets/whole_building_modularity.jpg" alt="不规则翼区 3D 等轴测剖视与 1 比 1 对应 3 层建筑平面蓝图" width="100%"/>
</p>

- **3D 整楼剖视与 2D 蓝图 1:1 严格对齐**：将左上角的 `hospital_clinic` 3 层等轴测剖视与下方 3 层蓝图直接对照——每一段阶梯状咬合内墙、U 型楼梯间与电梯井、铰链门、采光外窗、住院病床以及红白急诊推车均在三维空间中严格一一对应。

### 微观落镜 · 6 大主题人眼视角标志性室内空间（36 类房间配方）

<p align="center">
  <img src="docs/assets/six_themes_showcase.jpg" alt="6 大鲜明建筑主题典型标志性空间" width="100%"/>
</p>

### 生活细节精装（`v0.2`）· 四层室内填充、40 套 PBR 与透明玻璃隔断

<p align="center">
  <img src="docs/assets/v02_density_before_after.jpg" alt="Sillage v0.2 四层精装密度前后对比与透明玻璃隔断" width="100%"/>
</p>

- **告别稀疏样板间（密度提升 `2.55×–2.78×`）**：深度打通 50,072 件资产索引，按四层精装体系逐房填充——领域核心设备（Tier 1）、地毯/窗帘/绿植/软装（Tier 2）、墙面标识/白板/玻璃临街隔断（Tier 3）与防碰撞桌面微杂物（Tier 4）；配合 `--entropy --aging-days 14` 快速做旧，`< 1 s` 将崭新 `L1` 演化为充满真实生活余痕的 `L2` 快照。

---

## 3. 迈向 20 层混合用途摩天大楼与 OpenUSD 活跃楼层流式加载

<p align="center">
  <img src="docs/assets/v02_skyscraper_20f.jpg" alt="Sillage v0.2 20 层混合用途退台摩天大楼与 OpenUSD 活跃楼层流式加载" width="100%"/>
</p>

- **多段退台复合建筑体系**：`build_skyscraper(num_floors=20)` 自动构建 4.2 m 挑高石材**商业裙楼（`F00–F02`）**、深灰百叶**避难设备层**、蓝灰玻璃幕墙**中高层办公主塔（`F03–F13`）**与退台古铜框架**顶层酒店套房（`F14–F19`）**，贯通双 U 型消防楼梯间与高低区双电梯井群（总高 `73.5 m`、`138` 房间、`1,329` 物件）。
- **恒定显存 OpenUSD 流式加载**：`compile_streaming_tower()` 生成常驻外观代理层（`00_tower_shell_proxy.usd`）与 20 个独立逐层 OpenUSD `Usd.Payload` 子包（`floors/floor_XX/floor_XX.usda`）。当智能体从 `F00 → F10 → F19` 跨楼层移动时，`ActiveFloorStreamer` 动态 `Load/Unload` 仅保持 `[k-1..k+1]`（`<= 3/20` 层）驻留内存，在单张 RTX 4090 上将进程显存牢牢控制在 **`6.06–6.73 GB`**。

---

## 4. 无机器人自主活态世界（SimLife）与空间扰动场

建筑只是静态骨架，**自主运转的居民与空间本征物理场让环境真正“活”起来**：

<p align="center">
  <img src="docs/assets/living_world_simlife.jpg" alt="无机器人自主活态行人体系与门开角门控烟雾扩散" width="100%"/>
</p>

- **5 类可持久化、可 `0.0 m` 精准快照恢复的日常物理痕迹**：
  1. **铰链门开角留存**：行人通行后真实驱动并留存门扇开角（物理探针实测 `45.0°` 精准到位）
  2. **按真实轮廓防碰撞的推车/轮椅/托盘车/行李车移位**：全楼层 2D 轮廓净空校验，避免穿模与卡死
  3. **桌面小件投放与回收**：基于承载面空槽检测自动摆放或取走水杯、病历、包裹
  4. **房间照明回路开关**：随人员进出自动切控对应房间照明
  5. **楼层严格隔离的湿滑水渍与保洁响应**：水渍仅作用于当前楼板，并触发保洁人员前往清理
- **4 类以空间位置为单元的 3D 物理扰动场**：
  - **门开角实时门控的跨房间烟尘扩散（上图下排）**：药房内完全相同的烟源，门闭 `0°` 时走廊烟尘浓度仅 `0.040`（RGB MAE `0.098`）；行人将门推开至 `75°` 后烟雾顺门洞涌入走廊，浓度升至 `0.605`（RGB MAE `72.149`）——直接打通“人类行为副作用 ↔ 空间物理场”的因果耦合。
  - **3D AABB 门洞风场**：零机器人下直接驱动动态刚体（1F 风场内箱体吹移 `4.027 m`，1F 场外与 2F 正上方同 XY 箱体均 `0.0 m`）。
  - **楼层隔离湿滑摩擦场**：2F 湿滑区 `μ_s = 0.22`，1F 同一 XY 坐标仍严格保持干燥基准 `μ_s = 2.0`。
  - **凹多边形真实法向窗面眩光**：沿 L 形/阶梯形内凹外墙真实法向计算眩光方位，杜绝包围盒法向偏差。

---

## 5. 多灾种级联因果演化（`L1 → L2 → L3 → L4`）

从任意时刻的 `L2` 活态运行快照直接分叉，灾前建筑荷载与人类生活余痕共同构成真实结构破坏与多灾种级联次生灾害的物理起点：

<p align="center">
  <img src="docs/assets/v02_multihazard_causal.jpg" alt="Sillage v0.2 多灾种因果演化 — Voronoi 碎裂、火灾热红外与洪水浮力" width="100%"/>
</p>

- **Voronoi 预碎裂楼板与外露锈蚀钢筋（图 A–C）**：纯 Python 2D Voronoi 碎裂算法生成不规则多面体 3D 混凝土/红砖棱柱（自带 PhysX `convexHull` 碰撞）与锯齿破洞边缘外露钢筋（`relocated = 0`，62 个动态刚体烘焙后 30s 静置漂移 **`0.0 mm`**，OBB 切片恢复 **`22` 个可爬行空隙 / `105` 个被 AABB 误封单元**）。
- **动态火灾、墙体烟熏碳化与穿透浓烟的物理热红外（图 D–E）**：`CascadingHazardDAG` 驱动 `地震 → 火灾 → 洪水` 级联演化；`FireThermalEngine` 耦合门开角求解双区温度场（上层热烟 `532.6 °C`、`68 °C` 自动喷淋触发、累计烟熏 `soot = 1.0` 变黑墙体），并同步输出物理对齐的 **LWIR 热红外相机**画面，穿透暗烟清晰定位 `511 °C` 火核与右侧暗影中 `36.8 °C` 幸存者人形（图 E 最右侧）。
- **体积守恒浅水洪水与真实 PhysX 阿基米德浮力（图 F）**：`FloodHydroEngine` 保持全楼总水量 **`0.000 m³` 严格守恒**，支持经由 D7 楼板破洞向下跨层倾泻，动态更新半透明反光水面网格（水深 `0.33 m`），并向水下刚体施加真实阿基米德浮力与水流曳力（实测家具上浮 **`0.685 m`**、随流漂移 **`1.079 m`**）。
- **危险感知应急疏散与门控 3D 声学传播**：`EvacuationEngine` 基于实时火/水/塌方权重执行 Dijkstra 动态重规划，受困人员自动激活 `82 dB` 呼救声源；`AcousticPropagationEngine` 计算拓扑与门开角门控的 3D 声压场（关门 `51.49 dB` vs 开门 `66.49 dB`，隔声差 **`+15.0 dB`**）。

<p align="center">
  <img src="docs/assets/causal_disaster_evolution.jpg" alt="跨医院、酒店、仓储的因果灾前到灾后演化实测画廊" width="100%"/>
</p>

- **跨主题活态先验因果链**：在医院、酒店与仓储等不同建筑中，日常 `L2` 阶段被行人移位的推车与打开的房门均严格改变 `L3` 砸落与扩散轨迹，完整覆盖跨层塌穿（`D7`）、货架倾轧、斜压楼板空隙与楼梯间坍塌封堵（`D8`）。

---

## 6. 全 6 大主题与 `v0.2` 端到端实测汇总（RTX 4090）

以下 6 大主题均由**空楼几何自动反推**生成，并在单张 RTX 4090 上通过 **NVIDIA Isaac Sim 5.1（PhysX + RTX + `omni.anim.people`）** 完成全流程 `L1 → L2 → L3 → L4` 实测验证：

| 建筑主题 | 楼层 / 房间数（不规则） | L1 / L3 30s 静置漂移 | 铰链门探针 | 活态行人 / 骨骼缺失 | 快照恢复误差 | 跨层塌穿件数（`reloc=0`） | OBB 恢复爬行空隙 | Stage 泄漏 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hospital_clinic`**（综合医院） | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **20** | **90** | **0** |
| **`office_lab`**（办公科研） | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **21** | **49** | **0** |
| **`dorm_apartment`**（宿舍公寓） | 3F / 21 (9) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **19** | **98** | **0** |
| **`warehouse_factory`**（仓储轻工） | 2F / 14 (7) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **17** | **72** | **0** |
| **`retail_mall`**（商业综合体） | 3F / 24 (8，含中庭) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **18** | **84** | **0** |
| **`hotel_residence`**（酒店住宅） | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **15** | **52** | **0** |

完整分项量化表（含 `v0.2` 四层密度提升、20 层摩天大楼流式显存实测、Voronoi + 火灾热红外 + 洪水浮力 + 3D 声学 GPU 验收及空间扰动场对照实验）见 [docs/benchmark_results.md](docs/benchmark_results.md)。

---

## 7. 三档复现与跑通流程

无需 GPU、无需 Isaac Sim、无需下载大型外部资产包，即可在普通电脑上 30 秒内跑通完整逻辑链路：

### Tier 0 · 纯 Python（约 30 秒，仅需 CPU，无需 OpenUSD）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. 直接零仿真查询随仓附带的医院 L1 -> L2 -> L3 因果演化样例
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# 2. 构建四层精装医院 -> Fast-Forward 生活熵做旧 -> Voronoi + 地震/火灾/洪水级联 DAG
sillage build --theme hospital_clinic --dressing rich --time-of-day golden_hour --spec-only --out outputs/L1
sillage run --spec outputs/L1 --entropy --aging-days 14 --entropy-level 0.75 --spec-only --out outputs/L2_ent
sillage branch --l2 outputs/L2_ent/L2_snapshot --l1 outputs/L1 --hazards earthquake,fire,flood --fracture voronoi --spec-only --out outputs/L3

# 3. 秒级生成 20 层混合用途退台摩天大楼规范
sillage build --theme skyscraper_mixed --floors 20 --spec-only --out outputs/skyscraper_20f
```

### Tier 1 · 纯 OpenUSD 5 层场景与逐层 Payload 流式编译（约 2 分钟，无需 Isaac Sim）

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --dressing rich --procedural-only --out outputs/mall_L1
sillage build --theme skyscraper_mixed --floors 20 --streaming --procedural-only --out outputs/sky20_usd
pytest -q   # 全部 85 项测试通过（覆盖 v0.1 + v0.2 W1–W5）

python examples/01_empty_shell_to_usd.py
python examples/02_simlife_and_l2_snapshot.py
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/04_custom_embodiment_and_hdf5.py
python examples/05_skyscraper_streaming.py
python examples/06_cascading_fire_flood_dag.py
```

### Tier 2 · NVIDIA Isaac Sim 5.1 GPU 物理烘焙与 RTX 渲染

参考 [docs/quickstart.md](docs/quickstart.md) 与 [configs/env.example.sh](configs/env.example.sh) 配置 GPU 环境及可选外部写实资产包（PolyHaven CC0、GRScenes-100、NVIDIA Isaac Assets、Hunyuan3D 2.0、OpenVDB），一键复现全 6 主题与 `v0.2` 多灾种/摩天大楼端到端验证。

---

## 8. 外部依赖、开源协议与引用

- **开源协议**：本项目核心代码采用 **Apache-2.0** 协议（见 [LICENSE](LICENSE)）。运行依赖、可选外部资产/生成服务与方法参考的清晰边界均完整记录于 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md)。
- **作者署名**：**北京理工大学 Hansheng LIANG**（`Hansheng LIANG, Beijing Institute of Technology`）

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Living Multi-Floor OpenUSD Worlds and Causal Pre/Post-Disaster Data Infrastructure},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {0.2.0},
  license      = {Apache-2.0}
}
```
