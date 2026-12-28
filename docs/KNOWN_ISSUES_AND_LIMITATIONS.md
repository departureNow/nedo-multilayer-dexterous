# 已知问题与当前局限

Stage 32 的 6/6 PASS 描述六组指定回归。Contact-OGC-NeDO 是另一条探索线，采用独立的 PyTorch 物理模型、接触实现和训练协议。两条线的“零穿透”都须注明构型、测量原语和观测时段。[六组回归报告](../nedo-rigid-elastic/outputs/full_regression_report.json) · [四骨干评测](../contact-ogc-nedo/outputs/mlp_vs_transformer_results.json)

## 1. 大质量比下，薄布会穿膜，也会被夹死

重刚体快速压向软体时，AVBD/VBD 的局部块下降依次更新刚体、布和软体。罚力在间隙已经变小甚至变负后才纠偏。步内冻结接触集会漏掉新接触，分块迭代又需要多轮才能将载荷传到地面。增加局部刚度可能将薄布夹在两个相反法向之间，切向滑移被压制，仍有瞬态穿透。

只测布顶点到软体或刚体表面的距离，会漏掉软体顶点顶入布面内部（SoftVert→ClothTri），也会漏掉布边跨过刚体定向包围盒（ClothEdge→RigidOBB）。Stage XIV 提出双向点面、棱边接触与局部正交 OGC。现有基准对刚体检查布顶点和布边中点，离散采样仍可能漏过两采样点之间或时间步之间的穿越。全局 CCD 对整步统一缩短又可能让局部接触冻结全场，零间隙处直接使用对数障碍也会引入训练奇点。[方案与接触原语](contact_ogc_nedo_proposal.html) · [基准实现](../contact-ogc-nedo/bench_mlp_vs_transformer.py)

## 2. 纯自监督变分冷启动失效

- **上漂。** 在刚体与布质量比 100:1 的冷启动诊断中，约 97% 的样本处于压紧稳态。训练信号偏向卸载接触，向上移动刚体可降低局部接触能。V3 冒烟中，第一步刚体从 283.000 升至 283.235 mm，同步 L-BFGS 参考降至 280.285 mm。60 步中有 59 步上升，末态高于参考 67.572 mm。该轮三项穿透和翻转计数均为零，沉降仍然失败。[V3 冒烟记录](../contact-ogc-nedo/outputs/v3_smoke/smoke_results.json)
- **锁死。** 早期乘性预条件把网络修正绑在局部 Jacobi 方向上。局部更新相互抵消或步长被回溯压小时，网络难以给出跨夹层的协调位移，刚体停在约 280 mm。关闭回溯后仍可能过冲、反弹。[V2 冒烟记录](../contact-ogc-nedo/outputs/v2_smoke/mlp_vs_transformer_results.json)
- **跨步梯度捷径。** 多步 Pushforward 若漏掉步间 `detach`，后步损失可沿 BPTT 修改前步运动，使网络提前向上抬升刚体以规避后续接触。正式配置依赖 L-BFGS 参考轨迹蒸馏暖启动，结合位置与变分能量残差，后半程四步训练在每个物理步末分离状态。纯自监督冷启动仍未解决。[训练循环](../contact-ogc-nedo/bench_mlp_vs_transformer.py)

## 3. 单步精度不能保证 3.0 s 自回归稳定

以 L-BFGS 轨迹为参考，四种模型在参考状态输入下的单步刚体高度 RMSE 都小于 0.2 mm。改用模型自己的状态推进 180 步后，Pure-MLP、Graph-Transformer、MPNN-MLP 的刚体高度 RMSE 分别达到 **4.43、9.73、25.17 mm**，三者在该轨迹的穿透和翻转审计均为零。MPNN-MLP 的末帧高度误差已达 89.36 mm。轨迹 RMSE 与末帧误差是两个指标。

Global-Transformer 的 3.0 s 高度 RMSE 为 **80.87 mm**，累计记录 **383 次四面体翻转**（按步累计），最小 det(F) 为 −0.671。布到软体最大穿透 29.53 mm，软体反向顶入布面 15.33 mm，布到刚体指标仍为零。步后阻尼变分校正（Polish）是待验证方案，目前没有其精度或额外耗时的验收数据。[轨迹、穿透与翻转记录](../contact-ogc-nedo/outputs/mlp_vs_transformer_results.json)

## 4. 泛化、规模和质量比边界

Contact-OGC-NeDO 正式训练与轨迹评估仅覆盖刚体在上、布在中、软体在下的固定构型。5 kg 刚体、0.05 kg 布和 0.5 kg 软体合计 314 个节点（1 + 169 + 144）。侧夹、刚体在下的联合训练，以及 N > 2,000 的端到端训练尚未完成。N=1,500 和 4,000 的 H20 数据仅测固定初态下的单步延迟。正式结果采用单个种子 42，尚无跨种子误差范围。[评测配置与延迟定义](../contact-ogc-nedo/outputs/mlp_vs_transformer_results.json)

纯 NeDO Aniso-PolyDAT 面向中小质量比。24 分箱投影、焊缝和相对惯性子步改善了测试中的滑移与几何安全，但全身仍可能跟随滞后。20 m/s 冲刺中 v3b 峰值人体滞后 82.2 mm；20,000 顶点时完整 JointBody 约 7.3 FPS。极端质量比 >1,000:1 的紧夹仍需强耦合约束求解器。该数值是当前工程适用边界，尚无质量比扫描可给出精确失效阈值。[同规模分层计时](../nedo-rigid-elastic/outputs/polydat_ablation/same_scale_fps.json)

## 5. 已修复的典型故障和防假绿教训

| 历史现象 | 根因与修复 | 验收仍须观察 |
|---|---|---|
| XHand 显示 75–200 N | 线性读数漏乘压入深度比 p/r，又将双手四通道总和当作单手对向夹力。按势能导数取 k·p²/r，单手取拇指与其余手指合力的较小值。 | TNLC_042 左右手中位数约 3.58 N，峰值约 3.85 N，释放尾力 0 N。它是仿真力反馈，尚无实机传感器对照。 |
| 长裤底腿漏抓、四层布穿膜 | 原横移峰值 6.82 mm/步，超过 4.5 mm 接触包络。改为垂直释放、从外侧落指并内铲全部层，第二阶段摆渡延至 1.80 s，使峰值降到 3.78 mm/步。 | PL_001 与 PL_003 共 8 次重复均抓住四层，6/8 次视觉穿透为零。长裤同时要求 X/Z 跨度比 ≤0.70/0.88、面积缩减 ≥55%。 |
| 顶点审计假绿 | 旧圆锥实验 VertPen=0，锥尖却穿过布面 18.39–27.88 mm。加入反向顶点–面、锐边–布边接触，并以三角形求交复查。 | 分别记录锥尖、刀棱、布自交与人体相交，检查释放尾力与滞后。单帧、单向顶点距离和终态面积都不足以判定成功。 |
| 六组通过仍有残余穿透 | Stage 32 服装门限允许最多 5 个视觉穿透顶点且深度 <4.5 mm，并要求释放尾力 <1 N、末态高度 <14 cm 等。 | 十件衣物中八件为零，TNLC_042 和 DLLS_008 各有一个顶点，深度分别约 1.05 和 0.58 mm。12 层样本全部抓起，仍有 1 个顶点约 0.90 mm。 |

**多物体回归还存在独立的门限缺口。** 重金属罐的悬停竖直力/重量为 0.997、释放力为零，因而通过抓举门限，但视觉审计记录了 12 个穿透顶点，最大深度 **7.71 mm**。该脚本的通过条件检查抓取、滑移、搬运、释放、变形与受力平衡，未将视觉穿透纳入判定。[五物体逐项结果](../nedo-rigid-elastic/outputs/xhand_true_force_multi_obj/results_multi_object_force.json)

力控配置、审计与图表可交叉复核。[3.58 N 单件记录](../nedo-rigid-elastic/outputs/xhand_true_force_multi_obj/tnlc042_trueforce_4n_summary.json) · [十件衣物逐项数据](../nedo-rigid-elastic/outputs/multi_garment_true_force/benchmark_results.json) · [叠层结果](../nedo-rigid-elastic/outputs/max_layers_bench/max_layers_results.json) · [锥尖对照](../nedo-rigid-elastic/outputs/cone_tips_overshoot/cone_tips_summary.json)
