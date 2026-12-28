# NeDO 多层布料与灵巧操作复现包（Stage 25–32）

本仓库包含修改后的 NeDO 核心、XHand 操作基准、定量结果，以及独立的 Contact-OGC-NeDO 骨干对比实验。高速人体基准另需官方 `nedo-examples` 的 kick 和 basketball 场景，按配置放在仓库根目录的 `nedo-examples/` 下。

> **已知问题与当前局限**　大质量比紧夹薄布仍会出现穿膜和锁定。Contact-OGC-NeDO 的纯自监督冷启动未通过沉降测试；蒸馏暖启动后仍有长程漂移。Stage 32 服装回归允许有限深度的视觉穿透；多物体回归中，重金属罐通过抓举门限时仍有 7.71 mm 视觉穿透。各项失败数据、通过门限与适用范围见[已知问题与当前局限](docs/KNOWN_ISSUES_AND_LIMITATIONS.md)。

## Stage 29B–32 实测结果

- **全量回归 6/6 PASS。** 核心单测、六品类十件衣物、2–12 层布料、五种单手物体、尖锥与锐边、高速人体与揉团均通过各自门限。可在已激活环境中运行 `python nedo-rigid-elastic/run_all_feature_regression.py`。该脚本会更新本地同名结果文件。[归档报告](nedo-rigid-elastic/outputs/full_regression_report.json)
- **XHand 真实牛顿力控。** TNLC_042 实验使用 4.0 N 控制上限，左右手对向夹力中位数均为 **3.58 N**，最大峰值 3.85 N，释放尾力 0 N。Stage 32 十件衣物回归使用 20 N 上限，其中八件视觉穿透为零。[单件力控](nedo-rigid-elastic/outputs/xhand_true_force_multi_obj/tnlc042_trueforce_4n_summary.json) · [十件回归](nedo-rigid-elastic/outputs/multi_garment_true_force/benchmark_results.json)
- **Aniso-PolyDAT v3b。** 24 分箱与精确 3D Goldfarb–Idnani 有效集投影改善切向滑移；共形焊接覆盖 Kick 的 791 条拼缝，跨组件人体松弛与相对惯性 CFL 子步改善高速推进。20,000 顶点时，RTX 4090 实测 Solver CUDA Graph 为 64.5 FPS，完整 JointBody 为 7.3 FPS。[规模基准](nedo-rigid-elastic/outputs/polydat_ablation/same_scale_fps.json) · [演进记录](docs/evolution_notes.md)

## Contact-OGC-NeDO · 4× NVIDIA H20 骨干对比

刚体在上，刚体与布质量比 100:1，N=314。四种骨干并行训练，各 1,200 步。单步采用参考状态输入，3.0 s 列为 180 步纯自回归刚体高度对 L-BFGS 的轨迹 RMSE。穿透依次为布–刚、布–软、软顶布；翻转按步累计。延迟为 batch=1、步内两次迭代的完整一步。

| 骨干 | 单步刚体高度 RMSE (mm) | 3.0 s 高度 RMSE (mm) | 最大穿透 (mm) | 翻转 | H20 延迟 N=314 / 4,000 (ms) |
|---|---:|---:|---|---:|---:|
| Pure-MLP | 0.192 | **4.43** | 0 / 0 / 0 | 0 | 56.46 / 61.77 |
| MPNN-MLP | 0.117 | 25.17 | 0 / 0 / 0 | 0 | 63.50 / 66.45 |
| Graph-Transformer | **0.080** | 9.73 | 0 / 0 / 0 | 0 | 64.00 / 66.41 |
| Global-Transformer | 0.198 | 80.87 | 0 / 29.53 / 15.33 | 383 | 62.63 / 84.26 |

在已安装 PyTorch CUDA 和 Matplotlib 的环境中，可从仓库根目录运行 `python contact-ogc-nedo/bench_mlp_vs_transformer.py --out_dir runs/contact-ogc`。默认顺序评估四种模型，大网格仅测延迟。[原始 JSON](contact-ogc-nedo/outputs/mlp_vs_transformer_results.json) · [对比图](docs/figures/mlp_vs_transformer_charts.png) · [Stage XIV 方案](docs/contact_ogc_nedo_proposal.html)

> 完整数学推导、原版论文对比与交互式公式验算请直接用浏览器打开：[docs/nedo_improvements_whitepaper.html](./docs/nedo_improvements_whitepaper.html)。

### 视觉亮点一览（100% 纯 NeDO · NVIDIA Isaac Sim RTX + DLSS）

| 高速着装人体 20 m/s 冲刺 + `-20g` 暴停（Stage 28 vs Stage 29） | 2× 高动态飞踢 33.0 m/s（Stage 28 vs Stage 29） |
|---|---|
| ![Sprint 20m/s RTX A/B](./docs/figures/sprint_20ms_isaac_rtx_verify.png) | ![Kick 2x RTX A/B](./docs/figures/kick_2x_isaac_rtx_verify.png) |

| 真实双面 T 恤极致揉团 + 释放（`0/0/0` 零自穿插） | 三元完备碰撞（9 尖锥 & 5 刀刃 `0.00 mm` 零刺穿切穿） |
|---|---|
| ![T-Shirt Crumple RTX A/B](./docs/figures/crumple_tshirt_isaac_rtx_verify.png) | ![Razor Blades RTX A/B](./docs/figures/sharp_edges_isaac_rtx_verify.png) |

---

## 1. 目录结构

```text
nedo-repro-bundle/
├── README.md                              # 本复现指南
├── requirements.txt / environment.yml     # 锁定依赖配置
├── docs/
│   ├── nedo_improvements_whitepaper.html  # 交互式公式推导与对比白皮书网页
│   ├── evolution_notes.md                 # Stage 1–32 与 Contact-OGC-NeDO XIV–XV 演化日志
│   └── figures/                           # Stage 26–32 与骨干对比诊断与 Isaac Sim RTX+DLSS 核验图
├── patches/
│   └── nedo_github_modifications.patch    # 相对官方 nedo-github (df8f894) 的完整 diff 补丁
├── scripts/
│   ├── setup_env.sh                       # 一键建虚拟环境并安装依赖
│   ├── verify_env.py                      # 10 秒环境/GPU/资产/内核自检（覆盖 Stage 25–29）
│   ├── reproduce_max_layers.sh            # 复现 2–18 层多层布料极限抓举
│   ├── reproduce_10_garments.sh           # 复现 6 大品类 × 10 件真实衣物零调参回归
│   ├── reproduce_cone_tips.sh             # 复现 9 圆锥尖顶下落 1-way vs 2-way BV-CF 零刺穿对照
│   ├── reproduce_stage29_fast_human.sh    # 复现 Stage 29 随动参考系+非撕裂 DAT 高速人体与揉团 A/B 验收
│   └── reproduce_multiphysics.sh          # 复现统一刚柔耦合 / 密封气囊 / 100:1 AVBD
├── nedo-core/                             # 修改后的完整 NeDO 核心库（含 2026-12-05.pt）
│   └── nedo/{collision/{body.py,dat.py,joint.py}, energy/kernels.py, solver/joint_body.py, nn/...}
├── nedo-rigid-elastic/                    # 全部改进求解器、基准与渲染脚本（由 paths.py 统一寻址）
│   ├── paths.py                           # 可移植相对路径解析（支持环境变量覆盖）
│   ├── contact_aware_nedo.py              # 纯 NeDO 双 CUDA Graph 求解器（含 P2 夹持腔与三元完备碰撞）
│   ├── exact_intersection_audit.py        # GPU 精确三角形-三角形求交审计器（Warp BVH + Möller–Trumbore）
│   ├── bench_fast_human_and_crumple.py    # Stage 28–29 高速着装人体（kick/sprint）与极限揉团 A/B 基准
│   ├── export_stage29_usd.py              # Stage 29 三场景二进制 OpenUSD (.usdc) 与实时审计导出器
│   ├── render_stage29_isaac_rtx.py        # NVIDIA Isaac Sim RTX + DLSS 三场景电影级对比视频渲染器
│   ├── render_stage29_ab.py               # Stage 29 定量 A/B 与 3D 高亮对比绘图脚本
│   ├── bench_cloth_cone_tips.py / bench_cloth_sharp_edges.py
│   ├── export_triad_usd.py / render_triad_isaac_rtx.py / render_triad_collision_videos.py
│   ├── run_gam_nedo_xhand_fold.py / bench_multi_garment_fold.py / bench_max_layers_pinch.py
│   ├── xhand_kinematics.py / unified_nedo.py / rigid_body.py / nedo_contact_vcycle.py
│   ├── checkpoints/nedo_contact_aware_v6.pt
│   └── assets/bunny_tet.npz
└── assets/                                # 自包含运行资产（总计 ~52 MB）
    ├── xhand/                             # 官方左右手 XHand URDF + 26 个 CAD STL
    └── dexgarmentlab/
        ├── Model_HALO/GAM/                # 真实 PointNet++ GAM 代码 + 5 大品类权重
        ├── Env_Config/Utils_Project/      # 点云采样与归一化工具（无 Open3D 依赖）
        └── Assets/Garment/                # 10 件测试衣物真实 USD 网格
```

---

## 2. 环境准备与快速自检

### 硬件与系统要求
- **OS**：Linux x86_64
- **GPU**：NVIDIA CUDA GPU（Compute Capability ≥ 8.0，实测环境：RTX 4090, CUDA 12.8, Python 3.13 / 3.11）
- **显存**：≥ 8 GB（全量 10 件衣物与 18 层压测均在 6 GB 以内）

### 一键安装（推荐）
```bash
# 按本机 CUDA 版本可选设置 CUDA_TAG（如 cu124 / cu126 / cu128，默认 cu128）
CUDA_TAG=cu128 bash scripts/setup_env.sh
source .venv/bin/activate
```

### 使用已有 Python / Conda 环境
```bash
pip install -r requirements.txt
pip install --no-deps -e ./nedo-core
python scripts/verify_env.py
```

自检通过后将输出 `ALL CHECKS PASSED! Ready to reproduce Stage 25 benchmarks.`。

---

## 3. 一键复现核心实验与预期指标

### 实验 A：跨 6 大品类 × 10 件真实衣物零调参回归（10/10 PASS）
```bash
# 快速烟雾验证（圆领卫衣 + 原横向 4 层长裤，约 20 秒）：
bash scripts/reproduce_10_garments.sh --only 01_crew_tnlc042,07_trousers_pl001 --no-usd

# 全量 10 件回归（约 70 秒，结果输出至 nedo-rigid-elastic/outputs/multi_garment_bench/）：
bash scripts/reproduce_10_garments.sh --no-usd
```
**预期基线（RTX 4090，Stage 25 冠军档 `200Hz / 16-8it / 7 槽 Top-K / P0+P1+P2`）**：
- **通过率**：`10 / 10 PASS`
- **零粘手 / 零碎裂**：全部 10 件 `RelTailFn = 0.0 N`、`FinalFn = 0.00 N`、`EndShatter = 0`
- **平均面积压缩**：`~68.6%`（其中原横向长裤 `07_trousers_pl001` `-67% ~ -71%`、`08_trousers_pl003` `-57% ~ -65%`）
- **实时速度**：空闲 GPU 下 `45–75 sim-fps @ 30Hz`（`1.5×–2.5×` 超实时）

### 实验 B：多层布料纯摩擦极限抓举压测（12–17 层）
```bash
# 一键复现标准档 (65N: 2,4,8,12 层) 与高夹力极限档 (95N: 14,18 层)：
bash scripts/reproduce_max_layers.sh

# 单独快速验证 12 层满层稳定抓举（约 15 秒）：
python nedo-rigid-elastic/bench_max_layers_pinch.py --layers 12 --fn-limit 65
```
**预期基线**：
- **标准冠军档（`fn_limit=65N`）**：`2/2, 4/4, 8/8, 12/12` 满层稳定拎起并搬运 25 cm，`RelFn = 0.0 N`，0 爆点；
- **高夹力档（`fn_limit=95N`）**：`14/14` 满层稳定拎起，`18` 层实抓 **`17/18`**（触及 XHand 真手指夹口与 `r_jaw = 3.2 cm` 几何边界），全程 `RelFn = 0.0 N`。

### 实验 C：多物理场统一扩展（刚体 SVD / 密封气囊 / 100:1 AVBD）
```bash
bash scripts/reproduce_multiphysics.sh
```
- **统一刚柔布三合一（`run_unified_multiphysics.py`）**：单 GNN + 单次 CUDA Graph，~`458 Hz`，自由刚体稳态形变误差 `0.27 mm`。
- **密封充气袋 + 软体 Bunny（`run_sealed_airbag_bunny.py`）**：实时散度定理内压（`+1.3 Pa → +24.1 Pa`），零穿袋，~`214 Hz`。
- **100:1 大质量比 AVBD-NeDO（`run_avbd_nedo_demo.py`）**：~`177 Hz`，刚柔峰值穿透 `~0.22 mm`，零翻转。

### 实验 D：三元完备碰撞（`CV–BF + BV–CF + BE–CE`）——9 圆锥尖顶 & 5 刀刃/方棱零刺穿切穿（Stage 26–27）
```bash
bash scripts/reproduce_cone_tips.sh
python nedo-rigid-elastic/bench_cloth_sharp_edges.py
```
**预期基线**（单次 CUDA Graph、零重训）：
- **9 圆锥尖顶下落**（`8.3°` 极尖锥）：旧单向 `CV–BF` 刺穿 `18.39–27.88 mm (8/9–9/9)` → 新三元完备 **`0.00 mm (0/9)`**，`206–246 FPS`；
- **5 刀刃/方棱 `2.4 m/s` 高速砸刃**（`6.9°` 极薄刀刃 + `90°` 方棱）：旧单向切穿 `7.32 mm (3/5)`、仅 `+BV–CF` 仍切穿 `4.19 mm` → 完整三元 **`+BE–CE` 达 `0.00 mm (0/5)` 零切穿**，`191–198 FPS`。

### 实验 E：随动参考系 + 非撕裂 BodyDAT + 法向/切向解耦截断（Stage 28–30）
```bash
# 运行 Stage 29 统一配置全量 A/B 与消融验收（含 GPU 精确三角求交审计）：
bash scripts/reproduce_stage29_fast_human.sh
```
> 需搭配官方 `nedo-examples` 的 `kick` / `basketball` 资产以运行 Part A；Part B（方布与内置真实 T 恤 `TNLC_042` 揉团）100% 离线自包含运行。

**同一套零场景调参配置 A/B 对比（GPU `ExactIntersectionAuditor` 精确求交审计）**：

| 工况 | Stage 28 基线（`Kinematic` / `JointBody`） | **Stage 29 统一架构（`Comov + Non-Tearing + Decoupled`）** | 关键提升 |
|---|---|---|---|
| **kick 1× (16.5 m/s)** | `JB: Self=1394/196, Lag=11.5mm` | **`Self=464/0, BodyTri=0, Lag=0.0/0.0mm, BStr=1.00×`** | `Lag → 0.0 mm`, `sh1 → 0` |
| **kick 1.5× (24.8 m/s)** | `JB: BodyTri=17, Lag=1726.9mm, BStr=193.3×, 1.7 FPS` | **`BodyTri=0, Lag=33.0(p99/fin=0.0)mm, BStr=1.40×, 10.0 FPS`** | `Lag` 降 **52×**，**5.9× 提速** |
| **kick 2× (33.0 m/s)** | `JB: BodyTri=10, Lag=1728.6mm, BStr=213.0×, 1.5 FPS` | **`BodyTri=0, Lag=2.5(p99/fin=0.0)mm, BStr=1.13×, 7.2 FPS`** | `Lag` 降 **691×**，**4.8× 提速** |
| **sprint 10 m/s (-10g)** | `Kin: BodyTri=5903` / `JB: Lag=4740mm, BStr=630.3×, 3.5 FPS` | **`Self=0/0, BodyTri=0, Lag=96.7(fin=7.7)mm, BStr=1.37×, 35.2 FPS`** | `Self→0/0`, `BStr` 降 **460×**, **10.1× 提速** |
| **sprint 20 m/s (-20g)** | `Kin: BodyTri=2386` / `JB: Lag=11331mm, BStr=5137.2×, 3.1 FPS` | **`Self=0/0, BodyTri=0, Lag=130.7(fin=4.9)mm, BStr=1.49×, 38.0 FPS`** | `Self→0/0`, `BStr` 降 **3,448×**, **12.3× 提速** |
| **Part B 方布 / T 恤揉团** | `JB+Ring1: 0/0/0, sh1=0, BodyTri=0` | **`0/0/0, sh1=0, BodyTri=0, Lag=0.0mm (52.5 / 55.7 FPS)`** | **0/0/0 零退化** |

![Stage 29 A/B Diagnostics](./docs/figures/stage29_ab_diagnostics.png)

### 可选：Isaac Sim RTX + DLSS 离线光追渲染
若目标机器已安装 NVIDIA Isaac Sim（如 `ISAAC_PYTHON=/path/to/isaac/bin/python`）：
```bash
# Stage 25 多层彩虹布料双视角 PiP 视频：
python nedo-rigid-elastic/export_max_layers_usd.py
ISAAC_PYTHON=/path/to/isaac/python "$ISAAC_PYTHON" nedo-rigid-elastic/render_max_layers_isaac.py

# Stage 26–27 尖锥/刀刃三元完备碰撞对比视频：
python nedo-rigid-elastic/export_triad_usd.py
"$ISAAC_PYTHON" nedo-rigid-elastic/render_triad_isaac_rtx.py

# Stage 29–30 高速着装人体 (20 m/s 冲刺 / 33 m/s 飞踢) & T 恤揉团对比视频：
python nedo-rigid-elastic/export_stage29_usd.py
"$ISAAC_PYTHON" nedo-rigid-elastic/render_stage29_isaac_rtx.py
```

---

## 4. 环境变量自定义（接入外部资产或原仓库）
所有路径默认指向本打包目录，也可按需通过环境变量覆盖：
- `NEDO_ROOT`：指向自定义 `nedo-core` 目录
- `DEXGARMENTLAB_ROOT`：指向完整外部 `DexGarmentLab` 仓库（如需训练或评测其余上百件衣物）
- `XHAND_ASSET_DIR`：指向自定义 XHand URDF/STL 目录
- `ISAAC_PYTHON`：指定 Isaac Sim 的 Python 解释器路径

---

## 5. 将修改合入官方 `nedo-github`
如仅需将核心求解器/碰撞引擎改造合入你本地已有的官方 `nedo-github`（基线 commit `df8f894`），可直接应用补丁：
```bash
git -C /path/to/nedo-github apply /path/to/nedo-repro-bundle/patches/nedo_github_modifications.patch
```
