# 世界客户端与机器人适配

`WorldEnv` 负责管理 OpenUSD 场景、物理时钟、动态行人、事件调度、扰动与快照恢复；任何机器人或虚拟相机代理都作为客户端挂载进世界：

- 通过 `runtime.embodiments.registry.register(name, factory)` 注册客户端工厂。
- 标准客户端设置 `owns_stage = False` 并实现 `mount(stage, sim, world_root)`，由 `WorldEnv.mount_agent(agent)` 统一挂载，支持同一世界内零改动切换不同客户端：
  - `free_camera`：无机器人 6-DoF 虚拟相机代理（服务纯视觉导航、主动 EQA、World Model 采集与场景漫游，无需策略权重）。
  - `diff_drive`：轻量级差速轮式底盘（无需策略权重，用于快速碰撞/推物验证与解耦回归）。
- 历史 RL 封装（如 `lynx_s10_v7`、`lynx_s10_v8`）作为高精度轮足物理交互验证探针保留，当前通过 `owns_stage = True` 兼容 `ManagerBasedRLEnv`。

接入新本体（R09 等）时，实现 `EmbodimentAdapter` 的 `mount`（或 `load`）、`reset`、`step`、`telemetry`、`snapshot`、`restore`、`close` 与 `stream_metadata`，使用世界坐标米和 wxyz 四元数即可共用同一套 `WorldEnv`、查询接口和泛化 HDF5（`agents/<agent_id>`）记录格式。
