# 整车分支解码器训练

本目录提供 Toyota Yaris 5,055 个网格分区、36 组部件解码器的三套训练入口。三套配方共用 92 个训练工况、12 个验证工况和 12 个保留测试工况。

| 配方 | 入口 | 用途 |
|---|---|---|
| 原始三阶段训练 | [three_stage_v2_1209/hypertrain.sh](recipes/three_stage_v2_1209/hypertrain.sh) | 训练带部件路由的空间模型，拟合潜变量统计，再训练时序模型和联合微调模型。本次归档的 Stage2 第 749 轮由这套配方生成。 |
| 从第 749 轮启动专项微调 | [r08_s3_e749_1211a/hypertrain.sh](recipes/r08_s3_e749_1211a/hypertrain.sh) | 在 Stage3 对前排靠背泡沫、前舱压溃区、转向机构和座椅安装件增加专项采样、损失及验证。 |
| R11_1214 随机初始化训练 | [R11_1214/train.sh](recipes/R11_1214/train.sh) | 单机八卡训练空间与时序模型、三路局部残差、联合解码器和几何校正网络。按 [R11_1214 说明](recipes/R11_1214/README.md) 准备静态拓扑并启动，无需父权重。 |

## R08 两套配方的共享输入

按[整车示例说明](../README.md#prepare-the-example)安装配套的 PhysicsNeMo 模块、PyTorch 和 Mamba，并准备包含工况 HDF5、训练掩码及分区资产的 `vehicle_partition`。运行环境应能导入与配方中 `repo/main/physicsnemo/experimental/models/partitioned_mesh/` 一致的代码。启动器会逐文件校验。

以下命令均在共享的 `examples/vehicle_crash/branch_decoder/` 目录执行。两个节点应使用相同的环境及文件路径。默认从邻近的 `../vehicle_partition` 读取数据，也可以通过 `VEHICLE_PARTITION` 指定完整数据目录，通过 `PYTHON` 指定训练用的 Python 解释器。

两套配方均校验 Stage1 第 69 轮的起始权重。将已有的权重放置或链接到 `evaluation/v2_init_1209/parent.pt`，其 SHA-256 为 `1683718d7ea90f01d44629378c6241b1907c67192c4150f9a08ab2352444c0ec`。

## 运行三阶段训练

每个节点各执行一次以下命令。选择一个未使用过的运行名称，并在两个节点上使用相同的名称和端口。

```bash
export HYPERTRAIN_RUN_ID=r08-branch-decoder-run1
export GPUS=8 NNODES=2 HYPERTRAIN_PORT=29740
bash recipes/three_stage_v2_1209/hypertrain.sh
```

训练产物位于 `runs/hypertrain/$HYPERTRAIN_RUN_ID/`。模型规模、采样、一步预测选优和阶段交接条件见[三阶段配方说明](recipes/three_stage_v2_1209/README.md)。

## 从指定的 Stage2 第 749 轮运行 Stage3

该入口复现一次特定的联合微调。先将生成第 749 轮的原始运行目录放置或链接到 `runs/hypertrain/r08-v2-all-1209a/`，保留其中的 `spatial/`、`latent_statistics.pt`、`trajectory/` 和 `verification/`。脚本会读取 Stage1 模型、潜变量统计、配置和交接校验记录，并校验 `trajectory/stage3_parent_epoch749.pt` 的 SHA-256 为 `dec9d507ae64cf1dcd08d05a275b9b901961b14425ca4d2c1b35f29858021429`。

准备好上述父运行后，在两个节点上各执行一次以下命令。此入口使用固定的运行名称，输出到 `runs/hypertrain/r08-s3-e749-1211a/`。

```bash
export HYPERTRAIN_RUN_ID=r08-s3-e749-1211a
export GPUS=8 NNODES=2 HYPERTRAIN_PORT=29760
bash recipes/r08_s3_e749_1211a/hypertrain.sh
```

专项采样区域、损失权重及验证指标见 [Stage3 专项说明](recipes/r08_s3_e749_1211a/training/STAGE3_FOCUS.md)。两个训练版本各自使用的模型与训练源码哈希保存在 [Stage2 清单](metadata/stage2/source_manifest.json)和 [Stage3 清单](metadata/stage3/source_manifest.json)中。
