<div align="center">

# Sillage

### 面向具身智能的活态多层 OpenUSD 世界与因果灾前/灾后数据基础设施

*在机器人到来之前就已自主运转，在灾变降临之后仍保留完整因果先验的物理世界基座。*

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-10B981.svg)](pyproject.toml)
[![OpenUSD](https://img.shields.io/badge/Scene_Format-OpenUSD_5--Layer-EA580C.svg)](docs/architecture.md)
[![Themes](https://img.shields.io/badge/Aligned_Building_Themes-6_×_36_Room_Roles-7C3AED.svg)](#2-全楼尺度模块化与-6-大鲜明世界)

[English README](README.md) · [系统架构](docs/architecture.md) · [三档复现手册](docs/quickstart.md) · [6 主题实测汇总](docs/benchmark_results.md) · [外部依赖与协议](docs/assets_and_dependencies.md)

</div>

<p align="center">
  <img src="docs/assets/hero_banner.jpg" alt="Sillage L1 到 L4 完整演化生命周期" width="100%"/>
</p>

> **Sillage**（法语 `/si.jaʒ/`：空间中留存的余痕与尾迹）——既指行人在建筑内长期日常活动留下的真实物理痕迹（门开角、推车位移、桌面物件、湿滑水渍），也指灾前活态建筑先验在废墟拓扑中延续留存的因果余痕。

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

---

## 3. 无机器人自主活态世界（SimLife）与空间扰动场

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

## 4. 基于灾前活态先验的因果灾后演化（`L1 → L2 → L3 → L4`）

从任意时刻的 `L2` 活态运行快照直接分叉，灾前建筑荷载与人类生活余痕共同构成真实灾变的物理起点：

<p align="center">
  <img src="docs/assets/causal_disaster_evolution.jpg" alt="因果灾前到灾后多模式演化实测画廊" width="100%"/>
</p>

- **0 挪位自然跨层塌穿（图 1–3 · 医院分诊厅）**：直接在二层有家具荷载的区域开设自然破洞（`relocated = 0`），经 4 批时序 PhysX 烘焙，**20 件二层医疗家具与杂物**自然坠入一层分诊厅，烘焙后 30s 静置漂移 **`0.0 mm`**，并由 3D OBB 切片恢复出 **90 个可爬行空隙单元**。
- **活态先验驱动的真实因果链（图 4 · 酒店大堂 `L1 → L2 → L3`）**：日常运行 `L2` 阶段，酒店侍者已将大堂内的黄铜鸟笼行李车推出至走廊；`L3` 灾变发生时，二层大床与胡桃木行李架从破洞自然砸入刚刚腾出的大堂原位——完整印证“灾后状态严格依赖灾前运行历史”。
- **多模式结构破坏（图 5–6）**：支持重型货架跨层倾轧液压托盘车、斜压楼板空隙以及 U 型楼梯间坍塌封堵（迫使搜救机器人执行三维重规划）。

---

## 5. 全 6 大主题端到端实测汇总（RTX 4090）

以下 6 大主题均由**空楼几何自动反推**生成，并在单张 RTX 4090 上通过 **NVIDIA Isaac Sim 5.1（PhysX + RTX + `omni.anim.people`）** 完成全流程 `L1 → L2 → L3 → L4` 实测验证：

| 建筑主题 | 楼层 / 房间数（不规则） | L1 / L3 30s 静置漂移 | 铰链门探针 | 活态行人 / 骨骼缺失 | 快照恢复误差 | 跨层塌穿件数（`reloc=0`） | OBB 恢复爬行空隙 | Stage 泄漏 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hospital_clinic`**（综合医院） | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **20** | **90** | **0** |
| **`office_lab`**（办公科研） | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **21** | **49** | **0** |
| **`dorm_apartment`**（宿舍公寓） | 3F / 21 (9) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **19** | **98** | **0** |
| **`warehouse_factory`**（仓储轻工） | 2F / 14 (7) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **17** | **72** | **0** |
| **`retail_mall`**（商业综合体） | 3F / 24 (8，含中庭) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **18** | **84** | **0** |
| **`hotel_residence`**（酒店住宅） | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **15** | **52** | **0** |

完整分项量化表（电梯行程、共享资源争抢、连续 L2 人员评估、冻结几何 L4 幸存者变体、空间扰动场对照实验）见 [docs/benchmark_results.md](docs/benchmark_results.md)。

---

## 6. 三档复现与跑通流程

无需 GPU、无需 Isaac Sim、无需下载大型外部资产包，即可在普通电脑上 30 秒内跑通完整逻辑链路：

### Tier 0 · 纯 Python（约 30 秒，仅需 CPU，无需 OpenUSD）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. 直接零仿真查询随仓附带的医院 L1 -> L2 -> L3 因果演化样例
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# 2. 从零跑通：空楼反推 -> 建楼 -> SimLife 活态 -> 快照分叉灾变 -> 生命周期差分
sillage themes
sillage plan --theme hospital_clinic --out outputs/plan.json
sillage build --theme hospital_clinic --spec-only --out outputs/L1
sillage run --spec outputs/L1 --duration 120 --snapshot-at 60 --spec-only --out outputs/live
sillage branch --l2 outputs/live/L2_snapshot --l1 outputs/L1 --spec-only --out outputs/L3
sillage inspect --world outputs/L3
```

### Tier 1 · 纯 OpenUSD 5 层场景编译（约 2 分钟，无需 Isaac Sim）

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q   # 全部 78 项测试通过

python examples/01_empty_shell_to_usd.py
python examples/02_simlife_and_l2_snapshot.py
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/04_custom_embodiment_and_hdf5.py
```

### Tier 2 · NVIDIA Isaac Sim 5.1 GPU 物理烘焙与 RTX 渲染

参考 [docs/quickstart.md](docs/quickstart.md) 与 [configs/env.example.sh](configs/env.example.sh) 配置 GPU 环境及可选外部写实资产包（PolyHaven CC0、GRScenes-100、NVIDIA Isaac Assets、Hunyuan3D 2.0），通过 `scripts/run_all_themes_isaac.py` 一键复现全 6 主题端到端 GPU 物理与渲染验证。

---

## 7. 外部依赖、开源协议与引用

- **开源协议**：本项目核心代码采用 **Apache-2.0** 协议（见 [LICENSE](LICENSE)）。运行依赖、可选外部资产/生成服务与方法参考的清晰边界均完整记录于 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md)。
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
