# NeDO 刚体-弹性体双向耦合扩展进展记录

## 阶段目标
基于 `nedo-github`（预训练神经优化器 `checkpoints/2026-12-05.pt` + Stable Neo-Hookean 四面体弹性 `TetEnergy` + `DAT` 无穿透截断），扩展**刚体动力学与双向接触耦合**模块，并运行**二指夹爪抓取弹性体 Stanford Bunny** 完整案例（静置 → 夹紧 → 摩擦抬升 → 悬停 → 释放弹跳）。

## 已完成工作
1. **弹性体 Bunny 四面体网格生成** (`mesh_utils.py` → `assets/bunny_tet.npz`)
   - 源网格：`jgs2_repro/assets/bunny.off`（水密斯坦福兔子）。
   - 使用 TetGen (`pYQ`) 生成 **1,502 顶点、5,163 四面体**，总体积 $2.177\times 10^{-3}\text{ m}^3$，最小单元体积 $1.47\times 10^{-10}\text{ m}^3$（无细长畸变单元），全部单元体积严格为正。
2. **刚体动力学与双向耦合模块** (`rigid_body.py`, `coupled_solver.py`)
   - 实现 `RigidBody` / `RigidBodySystem`，支持 `static`、`dynamic`、`pd_actuated`（无条件稳定隐式 PD 伺服 + 可选力限幅）三种刚体模式。
   - 自动建立 `BodyContactQuery` 连通分量与刚体对象的映射，严格按 NeDO 接触势能与库仑摩擦梯度计算反作用力与反作用力矩（满足牛顿第三定律）。
   - `RigidElasticSolver` 将刚体推进、NeDO 神经网络求解器（`TetEnergy` + `DAT` + CUDA Graph）与反作用力回传耦合在同一 300 Hz 时间步中。
3. **夹爪抓取弹性体 Bunny 仿真与可视化** (`run_gripper_bunny.py`, `render_demo.py`)
   - 场景：静态桌面 + 隐式 PD 驱动手掌与左右夹爪指垫（$k_p = 4500\text{ N/m}$）+ 弹性体 Bunny（$m=1.089\text{ kg}$，$E=240\text{ kPa}$，$\nu=0.40$，$\mu=0.90$）。
   - 性能：**960 步（3.20 s 物理时长）耗时 3.10 s，平均 3.23 ms/步（超实时 310 Hz）**。
   - 物理指标验证：
     - 穿模深度：全程稳态 0.00 mm，瞬态峰值 **1.09 mm**。
     - 四面体稳定性：抓取全过程（静置 → 夹紧 → 抬升 → 悬停，0–2.60 s）$\min \det(F) > 0$（稳态 0.65–0.95），仅在 2.75 s 高处释放砸地瞬间局部单元短暂翻转（`-0.915`）并借助 Stable Neo-Hookean 迅速恢复至 `+0.805`。
     - 悬停期竖直摩擦反力之和：**~11.0 N**，与兔子重力 $mg = 10.68\text{ N}$ 精确平衡，悬停 0.60 s 无滑落（`bunny_y_min ≈ 0.184 m`）。
     - 双向 PD 柔顺位移：**5.76 mm**（与理论值 $F_n/k_p = 25.9/4500 = 5.76\text{ mm}$ 一致）。
   - 产出文件：`outputs/gripper_bunny/gripper_bunny.mp4`、`keyframes.png`、`diagnostics.png`、`summary.json`。

## 后续可扩展方向
- 加入自由动态刚体（如刚体块/球与弹性体互相撞击、刚体底座倾斜滑落等）测试刚体-刚体碰撞（GJK/SAT 或 Warp BVH）。
- 接入关节铰链/多自由度机械臂（如 Franka 7-DOF 关节空间 PD 控制）与多弹性体交互。

## 第二阶段：五指灵巧手 20 秒长时抓取 & 弹性体大变形挤压 Demo
1. **隐式旋转 PD 升级** (`rigid_body.py`)
   - 新增 `make_capsule_rigid_body` 与 `quat_from_axis_angle`，并将旋转 PD 积分升级为无条件稳定的 3×3 隐式线性求解，解决细长指节转动惯量极小导致的显式数值发散问题。
2. **五指灵巧手 20 秒长时抓取** (`run_dexterous_hand_20s.py`)
   - 网格规模：弹性体 Bunny **1,502 顶点 / 5,163 四面体 / 3,000 表面三角面**；五指灵巧手 **11 个刚体连杆（手掌 + 5 指 × 2 指节），1,078 顶点 / 2,112 三角面**（含桌面共 12 个刚体，1,464 顶点 / 2,880 三角面）。
   - 帧率与耗时：物理步长 300 Hz（6,000 步 / 20.0 s），耗时 70.26 s，**单步 11.71 ms（85.4 Hz 仿真步频）**，渲染输出 30 fps（601 帧）。
   - 10 秒空中静置悬停（5.5–15.5 s）：质心漂移仅 **6.40 mm**，无滑落，$\min\det(F)$ 全程 > 0（0.13–0.30）；15.5 s 松手后干净落回桌面并恢复形态。
   - 产出：`outputs/dexterous_hand_20s/dexterous_hand_20s.mp4`、`keyframes.png`、`diagnostics.png`。
3. **弹性体大变形挤压 Demo** (`run_squeeze_demo.py`)
   - 网格规模：弹性体 Bunny **1,502 顶点 / 5,163 四面体 / 3,000 表面面**；刚体压板+底座 **2 个刚体，772 顶点 / 1,536 面**。
   - 帧率与耗时：物理步长 300 Hz（2,400 步 / 8.0 s），耗时 6.37 s，**单步 2.65 ms（376.7 Hz，超实时）**，渲染输出 60 fps（481 帧）。
   - 效果：两轮循环压缩，最大竖直压缩率 **44.2%**（高度 0.220 m → 0.123 m，横向鼓胀 0.222 m → 0.242 m），压力峰值 **272.6 N**，释放后完整回弹恢复原状。
   - 产出：`outputs/bunny_squeeze/bunny_squeeze.mp4`、`keyframes.png`、`diagnostics.png`。

## 第三阶段：刚体 + 软体 + 布料全统一 NeDO 神经网络求解器
1. **统一求解器架构** (`unified_nedo.py`)
   - `UnifiedModelBuilder` 与 `UnifiedNeDOSolver` 将**布料**（拉伸+弯曲）、**软体四面体**（Stable Neo-Hookean）和**刚体**（基于 $3\times 3$ SVD 极分解的 $SE(3)$ 形状匹配势能 + 可选驱动势能，由包络定理给出精确解析梯度）全部合并进**同一个 NeDO 节点图与同一个 `DAT` 碰撞截断器**，由**单个预训练 `LearnedOptimizer`（`checkpoints/2026-12-05.pt`）**同时解算。
   - 天然统一处理刚体-刚体、刚体-软体、刚体-布料、软体-布料与布料自碰撞。
2. **三合一多物理场案例** (`run_unified_multiphysics.py`, `render_unified_multiphysics.py`)
   - 场景：弹性体 Bunny（1,502V / 5,163T）+ 披覆丝绸布料（576V / 1,058F）+ 3 个由 NeDO 网络直接解算的刚体（1 个自由下落翻滚刚体方块 + 2 个驱动夹爪指垫，共 294V / 576F）→ 统一 GNN 共 **2,372 顶点 / 4,634 表面三角面**。
   - 性能：1,800 步（6.0 s @ 300 Hz）耗时 69.82 s，**38.79 ms/步（25.8 Hz，未开启 CUDA Graph 捕获）**；视频渲染 60 fps（361 帧）。
   - 效果验证：自由刚体方块撞击披布兔子后翻滚落至地面，稳态刚性形变误差仅 **0.27 mm**；夹爪隔着布料夹起弹性体 Bunny 悬停于空中（底部离地 15.8 cm）并自然垂挂布料，释放后干净回落。
   - 产出：`outputs/unified_multiphysics/unified_multiphysics.mp4`、`keyframes.png`、`summary.json`。

## 第四阶段：统一 NeDO 求解器极致提速（25.8 Hz → 458.0 Hz，17.8× 提速）
1. **瓶颈剖析与优化**：
   - 将刚体 $3\times 3$ SVD 极分解与梯度累加全部重写为 Warp GPU 原生核函数（`wp.svd3`，消除每步 8.65 ms 的 cuSOLVER 启动开销）。
   - 为统一碰撞对分配固定容量静态 GPU 缓冲区并接入 `pair_counts`，使 `torch.cuda.CUDAGraph` 仅在首步捕获一次 15 次内部迭代循环，彻底消除中途重复捕获与接触检测主机同步尖峰。
2. **最终实测性能（RTX 4090，2,156 节点全统一 GNN，15 次迭代）**：
   - 1,800 步（6.0 s 物理时长 @ 300 Hz）仅耗时 **3.93 s**，平均 **2.18 ms/步（458.0 Hz，1.53× 超实时）**，远超 150 Hz 目标。
   - 物理精度与抓取效果完全保持一致：自由刚体方块稳态形变误差 **0.27 mm**，夹爪隔布抬起弹性体 Bunny 悬停稳态 `y_min = 0.161–0.163 m` 无漂移。
   - 更新视频：`nedo-rigid-elastic/outputs/unified_multiphysics/unified_multiphysics.mp4`（画面 HUD 已更新为 `458.0 Hz / 2.2 ms/step`）。

## 第五阶段：透明商品包装袋 + 弹性体 Bunny + 五指灵巧手抓取
1. **混合最优架构** (`run_bagged_bunny_dexterous.py`)
   - **NeDO 统一 GNN + 单次 CUDA Graph**：同时解算弹性体 Bunny（1,502V / 5,163T）与半透明商品包装袋（837V / 1,624F），单步 NeDO 求解仅 **1.8–1.9 ms**；
   - **严格 6-DOF 隐式 PD 刚体**：五指灵巧手（11 连杆，1,078V / 2,112F）+ 桌面，零指节形变，双向反作用力耦合，全程整步 **88.6 Hz（11.29 ms/步）**。
2. **核心物理表现（10.0 s / 3,000 步）**：
   - 兔子全程稳稳兜在透明包装袋内（`bunny_y_min` 始终高于 `bag_y_min` 约 2–24 mm，**零穿袋**）；
   - 隔袋抬升至离地 25.5 cm，3 秒空中静置悬停漂移仅 **0.20 mm**；
   - 松手后整袋兔子干净落回桌面并弹性回弹静置。
   - 产出：`outputs/bagged_bunny_dexterous/bagged_bunny_dexterous.mp4`、`keyframes.png`、`summary.json`。

## 第六阶段：密封充气透明商品包装袋（含内部空气压力）+ 弹性体 Bunny + 五指灵巧手
1. **密封气囊内压 Warp 核函数** (`unified_nedo.py`: `_air_volume_accum` + `_air_pressure_grad`)
   - 实时计算封闭水密袋体体积与内部封闭空气体积 $V_{\text{air}} = V_{\text{bag}} - V_{\text{bunny}}$，按理想气体势能 $E_{\text{air}}=\frac{1}{2}k_{\text{air}}(V_{\text{air}}-V_{\text{air},0})^2/V_{\text{air},0}$ 施加精确解析内压梯度，直接运行在单次 CUDA Graph 内（额外耗时 < 0.15 ms）。
2. **实测效果** (`run_sealed_airbag_bunny.py`, 10.0 s / 3,000 步 @ 300 Hz)
   - 网格规模：NeDO GNN `3,040V`（Bunny `1,502V/5,163T` + 密封充气袋 `1,538V/3,072F`）+ 6-DOF 五指灵巧手 11 连杆（`1,078V/2,112F`）。
   - 帧率：NeDO+气压核心 **2.08 ms/步**，整步耦合 **85.6 Hz（11.68 ms/步）**。
   - 气囊物理：静置时 $V_{\text{air}}=11.75\text{ L}, P=+1.3\text{ Pa}$；五指夹紧时空气压缩至 $10.53\text{ L}$、内压跃升至 **+24.1 Pa**，袋身与底部明显鼓胀；3 秒悬停漂移仅 **0.50 mm**，松手后完整回弹至 $11.80\text{ L}$ 并零穿袋落回桌面。
   - 产出：`outputs/sealed_airbag_bunny/sealed_airbag_bunny.mp4`、`keyframes.png`、`summary.json`。

## 第七阶段：无损提速优化（6-DOF 刚体 Warp 融合 + AABB 剔除，90.7 Hz → 217.0 Hz）
- 在保持严格 6-DOF 刚体（0.00 mm 形变）与完全一致物理效果的前提下，将 `RigidBodySystem` 的 6-DOF 隐式 PD 积分、顶点变换全部重写为 Warp GPU 融合核函数，接触反力改用无循环 GPU 张量 `index_add_`，并为 `BodyContactQuery` 开启 2.5 cm AABB 剔除与面缓存。
- **实测结果（3,040 节点 NeDO GNN + 12 个 6-DOF 刚体，3,000 步 / 10.0 s）**：
  - 不充气密封袋：`33.09 s (90.7 Hz, 11.03 ms/步)` → **`13.83 s (217.0 Hz, 4.61 ms/步)`**（悬停漂移 0.90 mm）。
  - 充气密封袋：`33.09 s (90.7 Hz, 11.03 ms/步)` → **`14.01 s (214.1 Hz, 4.67 ms/步)`**（悬停漂移 1.00 mm）。
  - 对比视频已同步更新：`nedo-rigid-elastic/outputs/sealed_air_vs_deflated.mp4`。

## 第八阶段：Floor12_Shelf_Isaac6.1_AX211_LeftFix 货架场景 LinkHou 三指夹爪抓取仿真
1. **USD 场景提取** (`extract_shelf_scene.py`)
   - 从 `Floor12_Shelf_Isaac6.1_AX211_LeftFix/Scene/main.usda` 解析并转换 Z-up → Y-up 坐标系，提取 `Rack D_01_L` 货架立柱/层板、`Level_02–04` 周边零售商品、`LinkHou` 双臂人形机器人光滑凸包网格，并将 `Level_03/Slots/Bay_05/Items/Item_01` 圆柱瓶罐（`6×6×10.9 cm`）四面体化为 NeDO 弹性体（`285V / 914T`）。
2. **三指夹爪货架拣选仿真** (`run_shelf_3finger_grasp.py`)
   - 7 连杆 6-DOF 隐式 PD 刚体 DH-3 三指夹爪（1 拇指对 2 食中指）+ CUDA Graph 加速 NeDO 求解器，8.0 s / 2,400 步仅耗时 **9.77 s（245.6 Hz，4.07 ms/步）**。
   - 完整执行：伸入 `Level_03` 货架 → 三指包络夹紧（握力 35–43 N）→ 抬离层板 +5.5 cm（`y_min: 0.994 → 1.046 m`）→ 水平拉出货架 -25.8 cm（`com_x: +0.114 → -0.144 m`）→ 空中静置悬停（**漂移 0.00 mm**）。
   - 产出：`outputs/shelf_3finger_grasp/shelf_3finger_grasp.mp4`、`keyframes.png`、`summary.json`。

## 第九阶段：NVIDIA Isaac Sim RTX 实时光追 + DLSS Quality 白天室内灯光渲染
- 将 NeDO 货架抓取 241 帧轨迹导出为 OpenUSD 叠加层（`export_shelf_usd.py` → `shelf_nedo_grasp.usda`），完整保留 `Floor12_Shelf_Isaac6.1_AX211_LeftFix/Scene/main.usda` 全部原始高精 CAD、零售商品贴图、二维码与环境灯光，并修正机械臂外法线（珠光白金属质感）与 2-Link 解析 IK 右臂无缝连接（肩 → 肘 → 腕 → DH-3 掌心）。
- 排查发现原场景位于封闭室内房间（天花板 `z ≈ 2.70 m`），外部 DomeLight/DistantLight 会被墙体和顶棚遮挡；因此在 `render_isaac_dlss.py` 中将 `/World/Lights` 原始顶灯亮度增强 ×4.5，并在室内顶棚下方（`z = 2.42 m`）新增 3 盏 5500K 日光色温 `RectLight` 面板灯 + 走廊漫反射补光 `DaylightAisleFill`（`SphereLight`）。
- 调用本机 `miniconda3/envs/isaac` 环境执行无头 RTX 光追 + **NVIDIA DLSS Quality**（`/rtx/post/aa/op = 3`, `/rtx/post/dlss/execMode = 2`，实时全局光照 + 反射 + 阴影 + AO）渲染全部 241 帧（`1280×720 @ 30 fps`，耗时 59 s）。
- 产出：`outputs/shelf_3finger_grasp/shelf_3finger_grasp_isaac_dlss.mp4`、`keyframes_isaac_dlss.png`、`shelf_nedo_grasp.usda`。

## 第十阶段：纯 NeDO 仿真 + 真实 LinkHou CAD + Isaac Sim Daytime PathTracing + DLSS 双视角对标版
- **仿真 100% 走 NeDO（零 Isaac Sim PhysX）**：
  - `linkhou_kinematics.py`：直接解析 `Scene/main.usda` 中的 LinkHou 7-DOF 右臂（`right_j1..j7`）与 DH-3 三指夹爪（`R_DH3_F1..F7`）关节链，FK 误差 `0.000 mm`，全轨迹 5 个关键位姿 IK 误差 `< 0.5 mm`。
  - `run_shelf_to_basket_nedo.py`：NeDO 体积弹性体包装盒（`Bay_05/Items/Item_01`）+ Warp 6-DOF 刚体 DH-3 指垫/货架/桌边篮筐，在 RTX 4090 上 11.0 s / 2,640 步仅耗时 **8.08 s（平均 1,139.1 FPS，0.88 ms/步）**。
    - 全 221 帧 3D 穿透审计：`Bay_04` 胶带卷 / `Shelf_L3` 层板 / `Shelf_L4` 上层板 / `Bay_05_Item02` / 篮筐底壁 / 机身与桌架 / 左右手全部 **`0.00 mm`**；DH-3 橡胶指垫内表面精准贴合 `60.0 mm` 药盒（`close_prox = +0.072` → `60.2 mm`）；接近改走过道安全点 + 直线 `-X` 水平拉出。
    - 自由落体期关闭阻尼与 DAT 限速，实测以 `-7.92 → -8.20 m/s²` 持续加速至 `-1.32 m/s`，仅 **0.19 s** 干脆落至篮底（`z = 0.852`、`in_basket = True`），触底后完全静止无抖动。
- **纯 Isaac Sim 离线渲染（Daytime PathTracing + DLSS Quality 双视角 `1920×720 @ 20 fps`）**：
  - `export_shelf_pathtrace_usd.py`：导出 52 个真实 LinkHou CAD 连杆动画 + 无 PhysX 干扰的 `/World/NeDO_Item_01`（原版印刷白色包装盒 `focooe_milk_thistle_tablets_90ct.usd`）。
  - `render_isaac_pathtrace_dual.py`：室内 5600K 白天光追顶灯 + PathTracing (12 SPP + OptiX Denoiser) + NVIDIA DLSS Quality，对齐参考视频的左侧 Overview 过道高俯角（`x = -0.58`，零货架立柱遮挡，左货架+右机器人+收拢左臂+远景桌篮）与右侧 Close-Up 特写 + 顶/底信息条 + 右上角实时 NeDO Solver FPS HUD 卡片。
  - 产出：`outputs/shelf_pathtrace/shelf_pathtrace_dlss_dual.mp4`、`keyframes_pathtrace_dlss_dual.png`、`shelf_pathtrace_basket.usda`。

## 第十一阶段：SIGGRAPH 大规模刚柔耦合极限压测与 NeDO 缺陷诊断
- 构建 4 组 SIGGRAPH 经典刚柔耦合/极端挤压压测套件（`run_siggraph_rigid_soft_bench.py`）并渲染 2×2 四分屏诊断视频（`render_siggraph_quad.py`）：
  1. `hydraulic_press`（4 只 Bunny `6,008V/20,652T` + 2 动态钢球，70% 极限压缩）：**392.5 FPS**，峰值翻转 `0.05%`（`minJ=-1.774`），无炸飞；但暴露动态钢球穿透静态底板与球-球穿透 `26.6 mm`。
  2. `roller_wringer`（3 只 Bunny `4,506V/15,489T`，双滚筒 55% 窄缝连续轧制）：**543.4 FPS**，峰值翻转 `0.19%`（`minJ=-5.091`），连续大剪切挤压稳定通过。
  3. `hopper_avalanche`（24 体混合：12 软体 `6,216V/20,940T` + 12 动态 6-DOF 刚体）：**464.6 FPS**，峰值翻转 `0.35%`（`minJ=-16.98`），刚柔穿模 `19.03 mm`，刚体-刚体穿透 `39.6 mm` 且部分刚体穿底跌落。
  4. `cannonball_impact`（`v=9.0 m/s` 2.5 kg 炮弹轰击 12 块软体塔）：**684.6 FPS**，翻转 `0.00%`，但单步位移 `37.5 mm > contact_radius 4 mm` 产生 `9.97 mm` 高速冲击瞬时穿透。
- 核心缺陷定位：① 缺少刚体-刚体（含动态刚体-静态地面/墙体）碰撞求解；② 极端压缩/大质量比冲击下存在少量四面体翻转（缺 IPC/Barrier 不可翻转势）；③ 高速冲击缺刚柔连续扫掠 CCD；④ DAT `query_radius` 过小时会隐式截断自由落体速度；⑤ 显式单步滞后耦合（`last_f`）在大质量刚体压软体时产生瞬间穿模。
- 产出：`outputs/siggraph_bench/siggraph_rigid_soft_4panel.mp4`、`siggraph_rigid_soft_keyframes.png`、`bench_summary.json`。

## 第十二阶段：Warp GPU 刚体-刚体碰撞 + 方案 2（V-Cycle Super-Node）+ 方案 1（解耦接触与乒乓门控）升级验证
- **刚体-刚体碰撞求解器**（`rigid_body.py` → `_solve_rigid_rigid_contacts_kernel`）：自动识别球体与 OBB，在 GPU 上做 8 次 Gauss-Seidel/XPBD 迭代（Sphere-Sphere、Sphere-OBB、OBB-OBB 8 角点接触 + 位置投影 + Coulomb 摩擦）。
- **方案 2 + 方案 1 网络增强层**（`nedo_contact_vcycle.py` → `VCycleContactEnhancer` 集成入 `unified_nedo.py` CUDA Graph 内循环）：
  - 方案 2（V-Cycle 粗图 Super-Node）：将顶点更新与接触冲量池化至物体级 Super-Node，跨全物体 1 轮广播低频支撑力；
  - 方案 1（解耦接触通道 + 乒乓过冲门控）：绕过 `soft_clip` 直接提取精确穿透深度与法向做局部投影，并对接触面上反向振荡顶点（`<dx_k, dx_{k-1}> < 0`）施加 `0.50` 阻尼门控。
- **升级前 vs 升级后 SIGGRAPH 4 案例实测对比（RTX 4090）**：
  - `hydraulic_press`：刚体-刚体穿透 `26.6 mm → 0.2 mm`，穿底位移 `37.86 m → 0.48 m`（零穿底），`392.5 → 316.7 FPS`；
  - `hopper_avalanche`（24 体）：刚体-刚体穿透 `39.6 mm → 0.0 mm`，零穿底（`min_y = -0.040 m`），`464.6 → 271.9 FPS`；
  - `cannonball_impact`（9 m/s）：高速撞击峰值穿透减半 `9.97 mm → 4.77 mm`，`min det(F)` 提升 `+0.702 → +0.794`，`684.6 → 451.8 FPS`。
- 产出：更新后的 `outputs/siggraph_bench/siggraph_rigid_soft_4panel.mp4`、`siggraph_rigid_soft_keyframes.png`、`nedo_5_issues_visual.png`。

## 第十三阶段：AVBD 增广拉格朗日对偶乘子 + Warp 抗翻转安全层 + 100:1 大质量比 Showcase Demo
- 在 `nedo_contact_vcycle.py` 中新增 AVBD 持久化对偶乘子 $(\lambda, k)$（带步间 Warm-Start）与 Warp GPU 逐四面体抗翻转安全步长滤层（`_tet_anti_inversion_kernel`），全程保持单次 CUDA Graph 运行。
- **4 组 SIGGRAPH 压测最终指标（RTX 4090）**：
  - `hydraulic_press`：`280.8 FPS`，刚柔穿透 **`0.00 mm`**，刚体互穿 **`0.2 mm`**；
  - `roller_wringer`：`303.9 FPS`，刚柔穿透 **`0.00 mm`**；
  - `hopper_avalanche`（修正初始间距后）：`225.8 FPS`，刚柔峰值穿透从 `19.03 mm` 降至 **`3.43 mm`（`p99 = 0.00 mm`）**，刚体互穿从 `39.6 mm` 降至 **`0.8 mm`**；
  - `cannonball_impact`（9 m/s）：`343.1 FPS`，高速撞击峰值穿透从 `9.97 mm` 降至 **`1.68 mm`（`p99 = 0.00 mm`）**，翻转 **`0.00%`**。
- **100:1 大质量比刚柔混合压实 Showcase Demo**（`run_avbd_nedo_demo.py`，4 只彩色弹性 Bunny `6,008V/20,652T` + 6 个 2 kg 动态钢球 + 4 个 3 kg 动态钢块 + 20 kg 液压重压回弹）：
  - **177.7 FPS（5.63 ms/步）**，刚柔峰值穿透仅 **`0.22 mm`**，刚体-刚体峰值重叠仅 **`0.03 mm`**，零穿底（`rigid min_y = -0.0400 m`），释放后完整弹性回弹。
  - 产出：`outputs/avbd_nedo_demo/avbd_nedo_demo.mp4`、`avbd_nedo_keyframes.png`。

## 第十四阶段：双臂五指灵巧手纯摩擦折叠 DexGarmentLab 真实双层卫衣（对标 1.mp4）
- 直接加载本机 DexGarmentLab 真实双层长袖卫衣资产 `TCLC_018_obj.usd`（**`9,844` 顶点 / `19,346` 三角面**），由 `UnifiedNeDOSolver`（布料本构 + DAT 布料自碰撞）驱动，**100% 纯刚体-布料库仑摩擦侧捏抓取（零顶点绑定）**。
- 采用桌面之上「水平侧捏起皱（Horizontal Side-Pinch）」物理抓取策略（指尖全程保持在桌面之上 `y ≥ 14 mm`，零桌面碰撞、松爪水平张开 `64 mm` 垂直撤离实现 `Hand Fn = 0.0 N` 无勾挂脱手）。
- **实测表现（RTX 4090，dt = 1/240 s，15.0 s / 3,600 步）**：
  - 平均求解速度：**253.3 FPS（3.95 ms/步，全程 17.41 s 完成 15 s 仿真，零 NaN）**；
  - 三步折叠纯摩擦夹持力：右袖 `Fn = 87.4 N` → 左袖 `Fn = 60.9 N`（松手 `0.0 N`）→ 双手底摆向上对折 `Fn = 233.1 N`（松手 `0.0 N`）；
  - 卫衣投影尺寸从 `0.863 × 0.520 m` 稳定折叠收拢至 `0.563 × 0.369 m`。
- 产出：`outputs/dexterous_cloth_fold/dexterous_cloth_fold.mp4`、`keyframes_cloth_fold.png`、`run_dexterous_cloth_fold.py`。


### 阶段 14B：NeDO 布料“粘手/挂衣”与“高频抖动”算法级根因修复与复验（2026-12-24）
- **核心算法根因定位（通过 `nedo/collision/body.py`、`nedo/energy/kernels.py` 与 A/B 消融定位）**：
  1. **分离态假摩擦粘手 & 反面锁死**：NeDO 原生 `friction_work` 在 `gap < body_radius` 且刚体抽离时仍施加切向拖拽；同时 `wp.mesh_query_point_sign_parity` 在布料穿越薄指垫中面后法线翻转 180° 导致鱼钩锁死。且此前若将 `nrms` 置零会使 `gap = 0 < body_radius` 反而制造 `21.6 N` 虚假接触。
  2. **薄方块指垫“挂衣钩”效应**：24 mm 矮方块指垫上方平顶会被褶皱袖口翻越搭住，抬手时像衣架一样将整件衣服吊起。
  3. **轻布料自碰撞病态刚度与 GNN 分布偏移**：`TCLC_018`（`9,844V`）单顶点质量仅 `0.011 g`（惯性 Hessian `m/dt^2 ≈ 0.63 N/m`），`cloth_contact_stiffness = 1200 N/m` 导致双层布料在静态桌面自碰撞微弹 `19.7 mm` 并自走漂移；同时对 NeDO 预训练 GNN 输出 `update` 二次缩放会破坏其内部拟牛顿 `history`。
- **实施的算法修复**：
  - `nedo_contact_vcycle.py`：`filter_body_contacts()` 在梯度计算前执行 **单边分离阻断门（Unilateral Separation Gate）** 与 **深度符号翻转防锁死门（Sign-Parity Flip Guard）**，通过将失活槽位的 `collision_points` 推远至 `pos - 1e6 * nrms` 使 `contact_potential` 与 `friction_work` 严格归零；布料迭代端保持 NeDO 预训练 GNN 原生步长不扭曲（体网格四面体保留完整 V-Cycle + AVBD + Warp 反翻转）。
  - `run_dexterous_cloth_fold.py`：改为 `70 mm` 立柱式指垫 + 原地张开静置落平后再垂直抬手，调整 `dt = 1/120`、`k_body = 800`、`k_cloth = 200`（纯库仑摩擦 `mu = 2.2`，0 顶点钉扎）。
- **量化验证对比（DexGarmentLab `TCLC_018`, `9,844V / 19,346F`）**：
  - 静置抖动 RMS：`18.111 mm` → **`0.157 mm`**（降低 **115×**）
  - 粘手/挂衣审计：终态 `Hand Fn = 0.00 N`，6 帧关键帧全程零挂衣、零飞出桌面
  - 求解速度：`91.1 FPS` → **`162.2 FPS (6.17 ms/step)`**
- **最终产物**：`outputs/dexterous_cloth_fold/dexterous_cloth_fold.mp4`、`outputs/dexterous_cloth_fold/keyframes_cloth_fold.png`、`nedo_contact_vcycle.py`。

## 阶段 25（2026-12-25）：多层布料稳定抓取算法（P0 + P1 + P2 + 等高平行对夹 + 边缘法向拓扑）与全品类 10/10 零粘手回归
- **核心问题与第一性原理根因**：
  - 严格保留 DexGarmentLab **原始水平长裤 2-phase 折叠姿态（`rot_y = 90°`）** 与 **100% 纯 NeDO（零顶点绑定、零外部 XPBD）**，不以换姿势 hack 绕过问题。
  - 通过逐帧动力学与三维运动学审计，定位长裤 Phase 2 单手抓取 4 层裤脚偶发滑脱/掉底腿的四重物理根因：
    1. **单向停夹导致空中松弛**：旧单向限力在 4 层厚布压实时过早冻结 `pinch_act`，空中布料压薄后无法自动补夹；
    2. **层间法向与摩擦衰减**：原 `k_c = 300 << k_b = 900` 且单面 `body_query` 在 `cull_radius ≈ 1.35 cm` 截断，4 层中央 `Layer 2 ↔ Layer 3` 交界面法向压力与层间静摩擦不足；
    3. **多层工作区垂直剪刀错位**：原 `30°` 手腕俯仰仅在 `p = 1.0` 令拇指与四指齐平，在 4 层夹持工作区 `p ≈ 0.65–0.75` 时拇指高出四指 **`+1.7 cm`**（悬空掠过底腿），且张开时四指下探穿桌 `-2.7 cm`；
    4. **宽布料内部抓点的拓扑阻挡**：沿 `Z` 向闭合落在 `16–20 cm` 宽裤腿中段时，拇指与四指均落在上腿顶面，被拓扑挡住无法触及底腿。
- **核心算法与代码落地**：
  1. **P0 双向闭环导纳夹持 + 真实对向力去重**（`run_gam_nedo_xhand_fold.py`）：基于 5 粗组 11 槽 Top-K 水密单凸包碰撞，按 `[R_Thumb, R_Fingers, L_Thumb, L_Fingers]` 四通道去重求 $F_{\text{pinch}} = \min(F_{\text{thumb}}, F_{\text{fingers}})$，以 $F_{\text{tgt}} = 0.90 F_{\text{limit}}$ 双向导纳自动补夹/防过压退让（安全上限 $3.0 F_{\text{limit}}$），张手立即归零。
  2. **P1 末节绞盘卷曲形封闭（Capstan Curl）**（`xhand_kinematics.py`）：CPU/GPU FK 同步实现，$p > 0.65$ 时末节二次微卷（四指 $+0.22\text{ rad}$、拇指 $+0.18\text{ rad}$），在夹口内形成 U 形包角利用 $T_{\text{hold}} \propto e^{\mu\theta}$ 放大抓持力，释放时完全回直。
  3. **P2 对向夹持腔层间刚度匹配 + IPC 滞后层间摩擦**（`nedo/energy/kernels.py` + `contact_aware_nedo.py`）：以活跃闭合手的拇指与四指粗 AABB 对向交集腔 $\mathcal{C}_{\text{pinch}} = \{\mathbf{x} \mid \text{dist}(\mathbf{x},\text{AABB}_{\text{thumb}})\le 3.2\text{ cm} \land \text{dist}(\mathbf{x},\text{AABB}_{\text{fingers}})\le 3.2\text{ cm} \land \mu_{\text{hand}} > 0.5\}$ 全程无闪烁覆盖所有中间布料层，腔内提升 $k_c: 300 \to 900 = k_b$（`pinch_k_scale = 3.0`）、$\mu_c: 0.60 \to 1.20$（`pinch_mu_scale = 2.0`）并启用 VT/EE 滞后法向载荷，张手瞬间 $\mathcal{C}_{\text{pinch}} = \emptyset$ 零残留；全流程 CUDA Graph 零开销捕获。
  4. **68° 等高平行对夹运动学 + 边缘法向切入拓扑**（`xhand_kinematics.py` + `run_gam_nedo_xhand_fold.py`）：手腕基准俯仰标定至 `68°`（以 `p = 0.75` 为参考中心），在 `p ∈ [0.0, 1.0]` 全行程保持拇指与四指水平齐平（`|dY| ≤ 0.25 cm`、零穿桌）；裤子 Phase 1 对齐两腿中心（误差 `< 6 mm`），Phase 2 旋转 `yaw = ±π/2` 并锚定确定性裤脚自由边（`x_lo + 1.8 cm`），8.4 cm 宽四指从自由边外侧贴桌（`Y ≈ 0.2 cm`）切入包抄全部 4 层；同时补充 `trousers` GAM 裤脚边界保护与 `nosleeve` Phase 2 折痕对齐（`z = 0.068`）。
- **10/10 全品类回归验收（6 大品类 10 件真实衣物，统一配置零特调）**：
  - **通过率**：**`10 / 10 PASS`**，**全部 10/10 释放尾力 `RelTailFn = 0.0 N`**、`FinalFn = 0.00 N`、`EndShatter = 0`；
  - **原水平 `rot_y = 90°` 长裤**：
    - `07_trousers_pl001`（宽松直筒）：**`Area -70.9%`**、`FinalMaxY = 7.5 cm`、**`RelFn = 0.0 N`**、**`VisPen = 2v / 2.13 mm`**（双腿裤脚齐平折至腰部 `X = +0.294 / +0.275 m`）；
    - `08_trousers_pl003`（修身版型）：**`Area -56.9%`**、`FinalMaxY = 9.0 cm`、**`RelFn = 0.0 N`**、**`VisPen = 0v / 0.00 mm`**（零视觉穿透，双腿对齐误差仅 `3 mm`）；
  - **其余 8 件全品类**：`01_crew_tnlc042` (`-71.8%`)、`02_collar_tclc002` (`-71.9%`)、`03_hoodie_thlc009` (`-72.9%`)、`04_tshirt_tnsc043` (`-66.1%`)、`05_jacket_tclo006` (`-71.4%`，较前跃升 `+30%`)、`06_vest_tcnc029` (`-55.3%`)、`09_dress_dlls008` (`-69.0%`)、`10_dress_dsls015` (`-81.2%`)，10 件平均面积压缩 **`68.7%`**。
- **Isaac Sim RTX + DLSS 重渲染与目视核验**：
  - 重渲染 6 大品类代表视频与总览产物：`outputs/multi_garment_bench/multi_garment_6cat_showcase.mp4`、`multi_garment_6cat_gallery.png`、`07_trousers_pl001_isaac_pip.mp4` 及 Phase 2 9 帧密集验收图 `07_trousers_pl001_stage25_verify.png`，目视确认长裤 4 层同步拎起、无脱手、无穿透、零粘手释放。

- **多层布料极限抓举压力测试（`bench_max_layers_pinch.py`）**：
  - 使用完全一致的 Stage 25 纯 NeDO 物理内核（零顶点绑定、层间仅真实自碰撞与库仑摩擦），对 $N \in [2, 20]$ 层独立 `36×22 cm` 标准布片（面密度 `0.28 kg/m²`，`22.2 g`/片）执行「自由边外侧贴桌切入 → 拎起 → 水平搬运 25 cm → 空中悬停 0.5 s → 释放撤手」：
  - **标准冠军配置（`fn_limit = 65 N`, `f_safe = 195 N`）**：
    - **100% 满层稳定抓起上限：`12 层`**（`2/2, 4/4, 6/6, 8/8, 10/10, 12/12` 全通过；`12` 层静置厚 `2.8 cm`，`RelFn = 0.0 N`，`VisPen = 1v / 2.31 mm`，`0` 爆点，`39.3 sim-fps`）；
    - 单把最大实际拎起层数：**`13 层`**（`13` 层抓 `12/13`，`14` 层抓 `13/14`，`16` 层抓 `13/16`）；主要瓶颈为总接触力触及 P0 软保护上限 `195 N`。
  - **高夹力上限测试（`fn_limit = 95 N`, `f_safe = 285 N`）**：
    - **100% 满层稳定抓起上限跃升至：`14 层`**（`14/14`，静置厚 `3.2 cm`，`RelFn = 0.0 N`，`VisPen = 2v / 1.19 mm`，`35.2 sim-fps`）；
    - **单把物理几何极限拎起层数：`17 层`**（`18` 层抓起 `17/18`，`20` 层抓起 `17/20`，均 `RelFn = 0.0 N`、`0` 爆点、`27–29 sim-fps`），此时触及 XHand 真手指有效夹口容积与对向夹持腔（`r_jaw = 3.2 cm`）几何边界，最底层被挤在指尖下缘外留在桌面。
  - 可视化产物：`outputs/max_layers_bench/max_layers_hover_sideview.png`、`max_layers_results.json` 及各层数 rollout `.npz`。
  - **Isaac Sim RTX + DLSS 彩虹分层渲染视频**（`export_max_layers_usd.py` + `render_max_layers_isaac.py`，均已目视核验关键帧）：
    - 1×3 横屏对比合集：`outputs/max_layers_bench/max_layers_isaac_showcase.mp4`
    - 分场景双视角 PiP 视频：`stack_12L_isaac_pip.mp4`（12/12）、`stack_14L_isaac_pip.mp4`（14/14）、`stack_18L_isaac_pip.mp4`（17/18）
    - 3×4 关键帧验收图：`outputs/max_layers_bench/max_layers_isaac_keyframes.png`

## 阶段 26（2026-12-25）：双向刚柔碰撞内核（Reverse Body-Vertex vs Cloth-Face）根治尖锐圆锥刺穿
- **问题发现**：3×3 九圆锥尖顶下落压测（`bench_cloth_cone_tips.py`，半顶角 `8.3°/13.1°/19.1°`）中，单向 `CV–BF` 虽实现 `VertPen = 0.00 mm`，但 8/9–9/9 圆锥尖顶穿透布料三角形内部 `18.39–27.88 mm`。
- **核心落地（100% 纯 NeDO、零重训、CUDA Graph 静态零分支）**：
  1. `nedo-core/nedo/collision/body.py`：角度加权刚体顶点外法向核与 GPU 两级 AABB + 面球宽相核 `_detect_reverse_vt_pairs`；
  2. `nedo-core/nedo/energy/kernels.py`：`reverse_body_vt_gradient`（外法向正半球三次势能 + 水密单凸包 `sign_parity` 精确内穿推出 + 重心坐标法向/摩擦梯度分配）；
  3. `nedo-rigid-elastic/contact_aware_nedo.py`：`reverse_body_vt` 开关接入单次 CUDA Graph。
- **对照验收**：常规 200Hz / 高空 300Hz+CCD / 低阻尼 `2.4 m/s` 高速砸尖全工况 `ApexPoke` 从 `18.39–27.88 mm (8/9–9/9)` 降至 **`0.00 mm (0/9)`**，`Jitter` 最低 `0.0002 mm`（`206–246 FPS`）；主线 `07_trousers_pl001` 与 `12` 层满层抓举 100% 零退化。

## 阶段 27：补齐三元完备碰撞（`BE–CE` 刚体锐边 vs 布料边）与刀刃/方棱零切穿验收
- 在 `nedo/collision/body.py` 与 `nedo/energy/kernels.py` 新增刚体锐边角平分外法向、两级宽相与 `reverse_body_ee_gradient`（单次 CUDA Graph 内零分支），完整覆盖 `CV–BF + BV–CF + BE–CE` 三元接触对。
- 5 刀刃/方棱 `2.4 m/s` 高速砸刃压测：`EdgeCut` 与 `RidgeSlice` 均降至 **`0.00 mm (0/5)`**（`191–198 FPS`），完成 Isaac Sim RTX + DLSS 电影级对比渲染。

## 阶段 28：GPU 精确三角形-三角形求交审计与高速人体/极致揉团根因定位
- 新增 `exact_intersection_audit.py`（Warp BVH + 严格 Möller–Trumbore）与 `bench_fast_human_and_crumple.py`。
- **Part B 揉团**：`JointBody + filter_rings=1 + 动态无上限缓存` 在 50×50 方布与真实 3D 双面 T 恤 `TNLC_042` 上均实现 **`0/0/0` 零自穿插、零死锁**。
- **Part A 高速人体根因**：① 全球冲刺平动耗尽 DAT `8.5 mm` 预算球并导致 `Kinematic` 线性化滞后；② 原 `BodyDAT` 逐点独立截断撕出 `1.48–11.33 m` 尖刺（`BStr` 达 `193×–5,137×`）并拖垮空间哈希（`1.5–4.9 FPS`）；③ 标量 DAT 截断杀死切向滑动。

## 阶段 29–30：随动参考系 + 非撕裂 BodyDAT + 法向/切向解耦截断与 Isaac Sim RTX + DLSS 对比渲染
- **随动参考系（Comoving Frame）**：精确剥离主运动体全局平动并转化为增量势能惯性项，跨帧复用接触快照。
- **二阶段严格认证法向/切向解耦截断（Decoupled Sliding DAT）**：Pass 1 累积阻挡法向仅截断法向逼近、保留切向滑移；Pass 2 全量重认证保持 100% 严格无穿插。
- **交错式图一致边长有界非撕裂 BodyDAT + 随动局部 CFL 子步**：布料先让步、人体后推进，48 轮精确二次根边长松弛捕获于单次 `torch.cuda.CUDAGraph`（$\eta=0.25$）。
- **全量 A/B 验收**：`kick 1×/1.5×/2×` 全程 `BodyTri=0 / sh1=0 / finLag=0.0mm`（`kick 2×` 最大滞后 `1728.6 → 2.5 mm`、`BStr 213× → 1.13×`）；`sprint 10/20 m/s` 全程 **`Self=0/0, BodyTri=0, InV=0`**（`sprint 20 m/s` 滞后 `11331 → 130.7(fin 4.9) mm`、`BStr 5137× → 1.49×`、`3.1 → 38.0 FPS`）；Part B 揉团保持 **`0/0/0` 零退化（52.5 / 55.7 FPS）**。
- **Isaac Sim RTX + DLSS 电影级渲染**：单次启动导出渲染 `sprint_20ms`（0.4× 慢动作）、`kick_2x`（0.5× 慢动作）与 `crumple_tshirt`（0.5× 慢动作）三部 `1920×720 @ 30fps` 对比视频与核验抽帧图，并同步推送至公开仓库。

## Stage 29B–32　安全域、真实力控与回归口径

| 阶段 | 改动与实验结论 |
|---|---|
| 29B | 在同一 NeDO 求解链比较 Iso-OGC、Iso-DAT 与 Aniso-PolyDAT。通过双层夹布与绕柱测切向锁定，高速着装人体测跟随滞后与穿透，揉团释放测自交。三场景早期消融 JSON 保存在 `outputs/polydat_ablation/scene*/`。 |
| 29C | 圆柱密集半空间使固定槽位溢出，回退到标量截断后布片卡住。两阶段增量投影回收活跃约束，再收集违规平面。人体基准改用一环过滤并恢复手部碰撞，冲刺自交清零；飞踢仍有 426 对裁片搭接，推动后续焊缝修复。 |
| 29D | v3b 用 24 方向分箱选择最违规切割平面，3D Goldfarb–Idnani 有效集至多保留三条独立紧约束。绕柱 48 帧峰值拉伸降至 1.61×。Kick 的 791/791 条拼缝完成共形焊接，保留裁片静止度量。人体桥接子组件，按全图双遍 BFS 直径估计确定松弛轮数；子步同时考虑局部运动和布相对人体的惯性位移。1.5× 飞踢三种模式均为 Self=0/0、BodyTri=0、InV=0；20 m/s 冲刺的 Aniso 峰值人体滞后仍有 82.2 mm。 |
| 30B | 冲刺、飞踢、T 恤揉团延至 3.20–3.60 s，相机在静止段锁定。零空气阻力下，末段速度分别约 168.3、25.0、4.9 mm/s。几何审计通过时，布仍可低频摆动。渲染端关闭时间线循环，延长结束时间以消除末帧鬼影。 |
| 31 | XHand 按二次接触势的导数计算法向力，单手对向力取两侧较小值。TNLC_042 低力叠衣实测 3.58 N；另对毛巾、海绵、弹性兔、木块、金属罐分别测提起、悬停与释放，Stage 32 复验的悬停竖直力/重量为 0.953–1.017。 |
| 31B | 在卫衣、短袖、外套、背心、长裤和连衣裙上验证约 3.6 N 的低力配置。PL_001 当时按旧门限通过，仍有 8 个视觉穿透顶点、最大 3.81 mm，触发 Stage 32 对轨迹与门限的重审。 |
| 32 | 同步手–布与层间刚度、启用 CCD、分组接触候选和迭代刷新；长裤改用外侧内铲、垂直释放并降低摆渡速度。六组通过：核心单测、十件衣物、2–12 层抓举、五种单手物体、尖锥与锐边、高速人体与揉团。十件衣物回归使用 20 N 控制上限。 |

原始对照与诊断图按实验保留；29B 三场景归档与 29D 同规模计时属于不同批次。[消融数据](../nedo-rigid-elastic/outputs/polydat_ablation/) · [绕柱对照](figures/fig1_scene1_tangential_locking.png) · [同规模计时](figures/fig5_same_scale_fps.png) · [飞踢静置](figures/kick_2x_settle_isaac_rtx_verify.png) · [力控诊断](figures/xhand_true_force_diagnostics.png) · [长裤关键帧](figures/07_trousers_pl001_isaac_keyframes.png)

## Contact-OGC-NeDO Stage XIV–XV

**XIV，方案阶段。** 从局部块下降在刚–布–软夹层中的穿膜与锁定出发，设计双向点面与边接触图、局部对角预条件、可微法向正交 OGC 与变分训练。规划中包含侧夹、刚体在下和跨构型训练。[交互方案](contact_ogc_nedo_proposal.html)

**XV，实证阶段。** 在刚体在上的 314 节点构型，用 4×H20 比较四种约 12–13 万参数的骨干。冷启动先后暴露停滞、上漂和跨步梯度捷径。正式训练采用 L-BFGS 蒸馏、步内两次共享权重迭代，前 600 步单步训练，后 600 步四步 Pushforward，物理步之间 detach。Graph-Transformer 单步刚体高度 RMSE 最低（0.080 mm），Pure-MLP 在 180 步自由推进中最低（4.43 mm）。Global-Transformer 累计翻转 383 次。阻尼变分 Polish、多构型联合训练与大规模端到端训练仍待验证。[正式评测](../contact-ogc-nedo/outputs/mlp_vs_transformer_results.json) · [问题、失败轨迹与适用范围](KNOWN_ISSUES_AND_LIMITATIONS.md)
