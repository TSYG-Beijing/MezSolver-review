# R11_1214 整车位移与几何连续性训练

这套配方在一台八卡机器上从随机初始化开始，依次训练空间自编码器、时序预测器、三路局部残差和几何校正网络。使用 92 个训练工况和 12 个验证工况。另有 12 个工况保留作测试。完整轨迹预测只读取第 0 帧响应，给定初始网格和速度，预测 5 至 150 ms 的 30 帧三维位移。

## 准备环境与输入

1. 按[整车示例](../../../README.md#prepare-the-example)安装 PhysicsNeMo、CUDA 版 PyTorch、Mamba 和训练依赖，并准备车辆数据。使用 Linux、Bash、GNU coreutils、`flock` 和 Python 3.11 或更新版本。原训练使用单机 8 张 H100 80 GB，依赖 NCCL 和 BF16。当前脚本固定为 8 个进程。
2. 确保运行环境导入的 `physicsnemo.experimental.models.partitioned_mesh` 与 [runtime/partitioned_mesh](runtime/partitioned_mesh) 一致。此处保存训练时的模块快照，完整 PhysicsNeMo 仍需单独安装。
3. `VEHICLE_PARTITION` 默认指向仓库的 [vehicle_partition](../../../vehicle_partition/README.md)。按其清单准备网格、SDF、材料权重、车轮与验证分区资产，并把原始 HDF5 数据放在清单指定的位置。训练需要各工况的位移、训练掩码和单元活动信息。
4. `TOPOLOGY_DIR` 应指向与本次训练一致的静态有限元拓扑目录。可使用 R11_1214 模型包中 `model/topology/` 或实例发布目录中的 `release/topology/`。只需要 `graph.json` 和 `graph.npz`，无需任何历史模型权重。此图与仓库中的分区网格用途不同，不能用 `mesh_5055.npz` 替代。启动时会校验 `graph.npz` 的 SHA-256。
5. 使用两个尚未创建的绝对路径。持久目录 `OUTPUT_DIR` 保存代码、日志、检查点和发布包。工作目录 `WORK11` 存放训练缓存和中间文件。参考运行占用约 243 GiB 临时空间，请预留余量。共享内存不足时可指定本地高速磁盘。

本配方仅提交源码和配置。原始工况、静态图文件、缓存和训练权重需在本地准备或由训练生成。

## 启动

在仓库根目录执行。先用合成样本在 CPU 上核对配对边监督、INT8 解码器的联合微调和几何校正。此步骤只需 NumPy 和 PyTorch。

```bash
RECIPE=examples/vehicle_crash/branch_decoder/recipes/R11_1214
export PYTHON=python3
bash "$RECIPE/train.sh" check
```

准备好外部输入后，在同一终端中设置实际路径。通过普通 Bash 进程执行一次，脚本会启动分布式训练。

```bash
export VEHICLE_PARTITION="$PWD/examples/vehicle_crash/vehicle_partition"
export TOPOLOGY_DIR=/path/to/model/topology
export OUTPUT_DIR="$PWD/runs/R11_1214"
export WORK11=/dev/shm/R11_1214
bash "$RECIPE/train.sh"
```

[train.sh](train.sh) 会将源码复制到运行目录，绑定对应的缓存目录，检查 Mamba CUDA 内核，然后顺序运行以下阶段。

| 阶段 | 脚本 | 训练及选模 |
|---|---|---|
| 分区与边采样 | [route.sh](route.sh) | 构建 parent16、part16 和 oblique16，按物理边建立跨区配对表。 |
| 空间与时序训练 | [launch_backbone.sh](launch_backbone.sh) | 空间模型 120 轮，每轮 32 步。预编码后训练时序模型 10,000 步。 |
| 三路残差 | [residual/train11.py](residual/train11.py) | 同一工况的边两端共享速度扰动。按各自尺度还原物理误差，比较量化后的 qs2 和 qs3。 |
| 联合微调 | [joint/train_joint.py](joint/train_joint.py) | 冻结时序状态，用整车几何损失联合训练 24 个空间解码器，共 6 轮。 |
| 几何校正 | [geometry/train_geo.py](geometry/train_geo.py) | 训练 20 轮，按整车位移、重点座椅共用节点和几何误差选优。校正幅度上限为 6 mm。 |
| 发布与复核 | [finish1214.sh](finish1214.sh) | 串联残差、微调、校正和发布，重新从第 0 帧预测 12 个验证工况，核对 390 项数值并校验文件摘要。 |

请使用顶层 `train.sh` 启动完整流程。`residual/run.sh` 和 `residual/verify11.sh` 是早期的局部阶段工具，直接使用会遗漏联合微调或几何校正。

## 查看进度和结果

在另一终端可用 `tail -f "$OUTPUT_DIR/logs/run.log"` 查看进度，或设好同一组变量后执行 `"$PYTHON" -B "$OUTPUT_DIR/progress1214.py"`。完整运行结束后检查以下文件。

```bash
test "$(cat "$OUTPUT_DIR/logs/finish.status")" = 0
(cd "$OUTPUT_DIR/release" && sha256sum -c SHA256SUMS)
cat "$OUTPUT_DIR/result.json"
```

模型清单位于 `release/model.json`，重载验证结果位于 `release/verification.json`。保留整个 `release/` 目录，推理需要骨干、三路解码器、已选几何校正层、节点映射与静态图。用 [inference1214.py](inference1214.py) 复核时应从已发布目录加载配套代码。

```bash
B="$OUTPUT_DIR/release"
source "$B/source/env11.sh"
export PYTHONPATH="$R11/residual:$PYTHONPATH"
DEST=$(mktemp -d "$OUTPUT_DIR/predict_XXXXXXXX")
"$PYTHON" -B "$B/source/inference1214.py" --release "$B" --out "$DEST" --case F005 --predict-only
```

## 与训练实例的对应关系

训练算法、模型实现和超参数配置来自 R11_1214 的已校验发布包。仓库新增统一入口和配对边自检。`env11.sh`、`launch_backbone.sh`、`finish1214.sh` 改用调用者的环境及运行目录标记，移除了原机器的目录限制。原训练中路由构建与骨干部分并行，本入口先构建路由再训练。
