# R08 全车三阶段训练

本仓库记录 Toyota Yaris 5,055 分区、36 组专项解码器的训练配方和可运行脚本。训练使用 92 个工况，验证使用 12 个工况。保留 12 个测试工况，不用于训练、调参、拟合潜变量统计或选优。

## 本次变更

1. 三阶段节点场损失在每帧每个有效分量内独立归一化。75% 使用材料因子乘以分区有效节点数的负二分之一次方。另 25% 在本批有监督的部件组之间均分，组内有效 PID 等分，再在 PID 的有效节点间均分。该比例不保证未抽中部件获得梯度。保留轮胎、接缝和接触专用采样。常规时序批次也使用按组采样。
2. 预先在未变形网格上为至少 2,048 个核心节点的分区计算第一主轴，按投影的稳定排序划为四个等频子区。保留原 128 维主编码，另由图编码器隐藏特征与观测位移提取 4 × 32 维局部差异。融合投影零初始化。小分区的附加通道恒为零，解码和潜变量监督都屏蔽这些通道。只有 158 个大分区使用额外信息，覆盖 974,758 个核心节点。后两阶段以 256 维输送潜变量，拟合附加通道方差时排除小分区。
3. 原一步模型保留为主分支，新增含时间步长比的限幅趋势、区域图邻居相对运动和残差分支。无邻边的分区只利用自身历史。Stage 1 一步场训练权重从 0.02 调到 0.10，潜变量权重保留 0.10。Stage 2 和 3 仍以初始帧和已知条件预测整条轨迹。
4. Stage 1 每轮在相同工况、目标帧和有效节点上计算重构与一步预测。一步只用 t−2 和 t−1 的真实历史，先解码再读取目标。原面板扩为 175 个分区、195,247 个核心节点，包含 36 组和两侧前排靠背泡沫。取第 2、9、16、23、30 帧，即 10、45、80、115、150 ms。选优分数为重构与一步的等工况、等方向标准化 MSE 各 50%，再加 0.1 ×（轮胎重构节点项 + 轮胎接口项）。分数越低越好。新旧任务的验证范围和公式不同，不能直接用 best_score 计算改进幅度。

## 运行环境

将仓库部署到 R08 活动目录内的 recipes/three_stage_v2_1209，使用该活动的 runtime/environment.sh、Toyota 数据、分区资产、PyTorch 2.8 CUDA 12.8 和 Mamba。repo/main/physicsnemo 下为固定的上游模型源码副本，启动检查会逐文件对比运行时。原始数据、Python 环境、凭据、训练权重和输出不进入 Git。

父权重位于活动目录的 evaluation/v2_init_1209/parent.pt，来自原分组训练 r08-parts-s1-1209a 的第 69 轮最佳模型。SHA-256 为 `1683718d7ea90f01d44629378c6241b1907c67192c4150f9a08ab2352444c0ec`。只载入网络权重，优化器、随机序列、学习率计划和选优历史重新建立。

两个节点均挂载相同 NAS。每节点运行一次相同的命令，并为每次提交使用一个未用过的任务名称与 HYPERTRAIN_RUN_ID。

```bash
export GPUS=8 NNODES=2 HYPERTRAIN_PORT=29740
export HYPERTRAIN_RUN_ID=r08-v2-all-1209a
bash recipes/three_stage_v2_1209/hypertrain.sh
```

| 阶段 | 轮数 × 每轮更新 | 峰值学习率 | 产物 |
| --- | --- | --- | --- |
| Stage 1 | 150 × 128 | 1e-4，预热 5 轮 | spatial/best.pt |
| 训练集潜变量统计 | 24 个训练工况 | — | latent_statistics.pt |
| Stage 2 | 900 × 256 | 1.5e-4 | trajectory/best.pt |
| Stage 3 | 200 × 256 | 7.5e-5 | joint/best.pt |

输出在活动目录 runs/hypertrain 下按任务名隔离。每个阶段通过 verify_handoff.py 校验后才进入下一个阶段。Stage 1 的 history.jsonl 分别记录 validation_reconstruction、validation_one_step 和含轮胎项的 validation。Stage 2 冻结空间网络，重训时序模型。Stage 3 联合微调空间和时序网络，并启用接触修正。分组模型使用 training/export_models.py 导出带路由元数据的 inference.pt。

## 回归检查

在部署目录运行下列命令。smoke_chain.py 从正式脚本获取参数，每阶段仅跑 1 轮 2 步，验证 1 个工况 2 个目标帧，使用独立的新目录。短测只检查链路可执行性。

```bash
source ../../runtime/environment.sh
export PYTHONPATH="$PWD/training:$PYTHONPATH"
"$PYTHON" -m pytest -q training/tests
export PARTS_WARM_START="$PWD/../../evaluation/v2_init_1209/parent.pt"
export PARTS_GROUP_FILE="$PWD/part_groups.json"
"$PYTHON" check_routing.py
SMOKE_RANKS=2 "$PYTHON" smoke_chain.py "$PWD/../../evaluation/smoke-$(date +%s)"
```

training/README.md 和 DATA_FORMAT.md 保存上游通用接口说明。本任务的具体启动参数以 train_vehicle.sh 为准。
