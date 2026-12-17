[English](README.md) · **简体中文**

# MezSolver 汽车碰撞预测

[`MezSolver_carcrash_test`](examples/vehicle_crash/training/README.md) 根据初始有限元网格、初始状态与车速预测碰撞后 150 ms 内的三维位移，每隔 5 ms 输出一帧。通过分区编码器和时序预测器学习整车运动，再用部件解码器和几何校正网络细化局部变形。

## v4 验证集与测试集结果

[完整复现报告](docs/benchmarks/yaris-1214/reproduction-v4.zh-CN.md) · [English reproduction report](docs/benchmarks/yaris-1214/reproduction-v4.md) · [v4 发布说明](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4) · [下载权重与推理脚本（1.11 GB）](https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v4/MezSolver_carcrash.zip)

本次复训使用预先生成的网格分区和拓扑图，在 **8 张 NVIDIA H100** 上从随机权重开始，完成三阶段训练、导出与验证，共用时 **1 小时 56 分 38 秒**。92 条轨迹用于训练，12 条验证轨迹用于选择模型。冻结权重后，再用另外 12 条测试轨迹评估模型。下表两组结果各覆盖 360 个预测帧。

| 指标 | [验证集](docs/benchmarks/yaris-1214/metrics-v4/validation.csv) | [测试集](docs/benchmarks/yaris-1214/metrics-v4/test.csv) |
| --- | ---: | ---: |
| 合位移 RMSE | **2.7948 mm** | **2.6121 mm** |
| 合位移平均相对 L2 误差 | 0.4820% | 0.4661% |
| 三维位置 RMSE | **4.2101 mm** | **3.9380 mm** |
| 位置平均相对 L2 误差 | 0.1644% | 0.1532% |
| 位移向量平均相对 L2 误差 | 0.7634% | 0.7259% |
| 位移向量合并相对 L2 误差 | 0.9223% | 0.8662% |
| 150 ms 三维位置 RMSE | 6.8678 mm | 6.3063 mm |

在同一测试集上，与 [v3](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3) 相比，v4 的位置 RMSE 降低 0.0098 mm，合位移 RMSE 增加 0.0071 mm，两项变化均小于 0.3%。测试车速为 40.2–59.8 km/h，结果反映同一车型、同一网格在训练车速范围内的插值预测能力。

## 在 CPU 上运行 v4 样例

请在独立环境中安装 Python 3.11 或更高版本及与之兼容的 PyTorch。然后从仓库根目录执行以下命令，选用新的解压目录和输出文件名。

```bash
python -m pip install nvidia-physicsnemo==2.2.2 numpy h5py jaxtyping packaging omegaconf
python examples/vehicle_crash/inference/download_assets.py --output MezSolver-v4
python examples/vehicle_crash/inference/verify_release.py --bundle MezSolver-v4 --model MezSolver-v4/model --benchmark docs/benchmarks/yaris-1214/metrics-v4
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cpu --check
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cpu --threads 4 --out prediction.npz
```

推理脚本自动加载已校验的 v4 模型快照。**46.7 km/h** 样例输出 1,488,757 个节点的 30 帧三维位移，保存在 `prediction.npz` 中，文件约 542 MB。校验脚本通过逐帧统计量复算验证集与测试集指标。重新对全部 24 条轨迹运行推理和评分仍需外部仿真数据。

[推理指南与 CUDA 使用方法](examples/vehicle_crash/README.md#run-the-released-model) · [ZIP 校验值](examples/vehicle_crash/reference/MezSolver_carcrash.zip.sha256) · [无需下载权重即可复算指标](#运行检查)

## 验证 CUDA 推理的可重复性

使用 **46.7 km/h** 样例，在同一张 H100 上独立运行两次确定性推理，输出的 NPZ 文件逐字节一致。仓库推理入口默认使用 v4 发布包中的冻结模型。另行用 [PhysicsNeMo Fork 版本 `fd67d5b818e7`](https://github.com/TSYG-Beijing/physicsnemo/commit/fd67d5b818e70e10f8b7d730bacfdb6f9a0cdd41) 加载相同权重，全部 133,988,130 个位移分量与冻结模型一致。

按[指南安装 CUDA 和 Mamba](examples/vehicle_crash/README.md#forecast-on-a-cuda-gpu) 后，沿用上方已解压的推理包，选择两个新的输出文件名。

```bash
I=examples/vehicle_crash/inference
python "$I/inference.py" --bundle MezSolver-v4 --device cuda --deterministic --out first.npz
python "$I/inference.py" --bundle MezSolver-v4 --device cuda --deterministic --out second.npz
python "$I/verify_release.py" --comparison-mode numerical \
    --reference-prediction first.npz --prediction second.npz \
    --max-rmse-mm 0 --max-node-error-mm 0
```

H100 确定性预测与四线程 CPU 预测之间的节点 RMSE 为 **0.002477 mm**，最大节点偏差为 **0.286175 mm**。验证范围见[复现报告](docs/benchmarks/yaris-1214/reproduction-v4.zh-CN.md#cuda-确定性推理)，固定摘要校验与跨设备对比方法见[校验指南](examples/vehicle_crash/README.md#check-the-shared-model-and-cpu-prediction)。

## 模型与训练资料

| 入口 | 用途 |
| --- | --- |
| [模型 API 与实际调用位置](docs/api/models/MezSolver.rst) | [编码、时序演化和节点解码](docs/api/models/MezSolver.rst#model-interface) · [整车训练调用流程](docs/api/models/MezSolver.rst#trace-the-vehicle-workflow) |
| [有限元网格分区 API](docs/api/models/MezSolver.rst#partition-a-finite-element-mesh) | [可选的工程分区调整](docs/api/models/MezSolver.rst#optional-engineering-adjustments) · [重建 5,055 个训练区域](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#rebuild-the-training-mesh) |
| [有限元网格预处理](docs/api/models/MezSolver.rst#build-a-finite-element-graph-on-cpu) | [从本地有限元数据重建整车拓扑图](examples/vehicle_crash/README.md#regenerate-the-graph-from-local-fe-data) |
| [整车训练入口](examples/vehicle_crash/training/run_all.py) | [Python 启动与卡数设置](examples/vehicle_crash/training/README.md) · [下载或校验静态图](examples/vehicle_crash/README.md#static-topology) · [训练代码索引](examples/vehicle_crash/training/README.md#find-the-training-code) · [查看进度](examples/vehicle_crash/training/README.md#monitor-and-verify) |
| [分阶段训练](examples/vehicle_crash/training/README.md#run-one-stage-at-a-time) | [1. 空间自编码器](examples/vehicle_crash/training/train_stage_1.py) · [2. 时序演化器](examples/vehicle_crash/training/train_stage_2.py) · [3. 残差训练、联合微调和几何修正](examples/vehicle_crash/training/train_stage_3.py) · [三阶段配置](examples/vehicle_crash/training/config) |
| [单卡与多卡训练](docs/api/models/MezSolver.rst#configure-vehicle-training-on-one-or-more-gpus) | [逐卡预检与 NCCL 通信检查](examples/vehicle_crash/training/README.md#check-your-gpus) · [梯度累积、训练精度和显存配置](examples/vehicle_crash/training/README.md#effective-batch-size) |
| [从仓库运行整车推理](examples/vehicle_crash/README.md#run-the-released-model) | [下载并解压](examples/vehicle_crash/inference/download_assets.py) · [校验发布包与测试结果](examples/vehicle_crash/inference/verify_release.py) · [运行推理](examples/vehicle_crash/inference/inference.py) |
| [共享模型](physicsnemo/experimental/models/MezSolver/model.py) | 分区自编码器、时序预测器和网格修正网络 |
| [整车训练](examples/vehicle_crash/README.md) | 准备 5,055 个网格分区、外部响应数据和静态拓扑 |
| [网格分区原理与可视化](examples/vehicle_crash/vehicle_partition/PARTITIONING.md) | [对比自动分区与工程调整后的分区](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#optional-engineering-adjustments)，复核座舱合并，查看整车、座舱和车轮分区 |
| [v4 模型记录](examples/vehicle_crash/MezSolver_carcrash_test.json) | 核对模型摘要与评测指标 |

## MezSolver汽车碰撞案例

以下动图、云图、曲线和多模型对比表均来自 **v3 参考模型的历史评测**。本次八卡复训的结果见 [v4 复现报告](docs/benchmarks/yaris-1214/reproduction-v4.zh-CN.md)。

![46.0 km/h 下 FE 与 MezSolver 的整车、纵向半剖面和车头变形对比，0–150 ms](docs/benchmarks/yaris-1214/figures/46.0-kmh-crash.gif)

**46.0 km/h · 0–150 ms**　左侧为有限元（FE）仿真，右侧为 MezSolver 预测。从上到下依次为整车、纵向半剖面和车头近景。两列同步播放初始状态及 30 个原始时间帧，颜色表示合位移。

[中文完整报告](docs/benchmarks/yaris-1214/README.md) · [Full report in English](docs/benchmarks/yaris-1214/README.en.md) · [逐工况结果](docs/benchmarks/yaris-1214/cases.csv) · [逐帧结果](docs/benchmarks/yaris-1214/frames.csv)

**MezSolver 在 12 个测试工况中的整车合位移 RMSE 和三维位置 RMSE 均最低。** 汇总全部测试工况后，与 GeoTransolver 相比，两项误差分别降低 **66.67%** 和 **56.33%**。

GeoTransolver、HMGN 和 GNN + Temporal 三个对比模型均基于 NVIDIA PhysicsNeMo 的原生模型代码实现。四种模型使用同一有限元网格和相同的训练、验证、测试划分，测试车速覆盖 40–60 km/h。每个工况从 5 ms 到 150 ms 共输出 30 帧，每个模型共评估 535,915,751 个有效节点帧。每个测试车速与最近训练车速的差值均小于 0.2 km/h。图表中的车速保留一位小数。

| 模型 | 合位移<br>RMSE (mm) | 合位移<br>平均相对 L2 (%) | 三维位置<br>RMSE (mm) | 三维位置<br>平均相对 L2 (%) | 位移矢量<br>平均相对 L2 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MezSolver | **2.605** | **0.4649** | **3.948** | **0.1536** | **0.7278** |
| GeoTransolver | 7.816 | 1.9267 | 9.039 | 0.4067 | 2.2026 |
| HMGN | 41.551 | 8.8930 | 56.067 | 2.4753 | 12.0940 |
| GNN + Temporal | 85.864 | 17.6821 | 98.990 | 4.2522 | 20.7116 |

### 整车三维云图

有限元（FE）结果、MezSolver 和 GeoTransolver 的预测结果采用相同视角，按真实比例显示变形。整车合位移云图的色标范围为 0–1,000 mm。

误差云图在有限元变形表面上显示**预测值减去有限元真值**的结果。合位移误差取两个位移矢量的长度之差，位置误差分别计算 X、Y、Z 三个方向的坐标差。整车误差云图统一采用 −100 至 +100 mm 的 coolwarm 色标，蓝色表示负值，灰色表示零，红色表示正值。

**46.0 km/h · 150 ms** — [合位移有符号误差](docs/benchmarks/yaris-1214/figures/46.0-kmh-150ms-mag-error.png) · [X、Y、Z 位置分量误差](docs/benchmarks/yaris-1214/figures/46.0-kmh-150ms-error.png) · [前盖板轮廓](docs/benchmarks/yaris-1214/figures/46.0-kmh-profile.png) · [前盖板时序曲线](docs/benchmarks/yaris-1214/figures/46.0-kmh-history.png)

![46.0 km/h · 150 ms · 有限元、MezSolver 和 GeoTransolver 的整车合位移云图](docs/benchmarks/yaris-1214/figures/46.0-kmh-150ms.png)

**57.6 km/h · 150 ms** — [合位移有符号误差](docs/benchmarks/yaris-1214/figures/57.6-kmh-150ms-mag-error.png) · [X、Y、Z 位置分量误差](docs/benchmarks/yaris-1214/figures/57.6-kmh-150ms-error.png) · [前盖板轮廓](docs/benchmarks/yaris-1214/figures/57.6-kmh-profile.png) · [前盖板时序曲线](docs/benchmarks/yaris-1214/figures/57.6-kmh-history.png)

![57.6 km/h · 150 ms · 有限元、MezSolver 和 GeoTransolver 的整车合位移云图](docs/benchmarks/yaris-1214/figures/57.6-kmh-150ms.png)

两个车速各有 30 帧。逐帧比较四种模型，MezSolver 在**全部 60 帧**的整车合位移和三维位置 RMSE 上均最低。在 57.6 km/h 下，MezSolver 全时段的三维位置 RMSE 为 4.369 mm，GeoTransolver 为 10.715 mm。

### 纵向半剖面变形对比

![46.0 km/h 下 FE、MezSolver 和 GeoTransolver 在 35、75、150 ms 的纵向半剖面变形对比](docs/benchmarks/yaris-1214/figures/46.0-kmh-half-section.png)

**46.0 km/h**　从上到下依次为 35、75、150 ms，从左到右依次为 FE、MezSolver 和 GeoTransolver。沿初始纵向中心面剖开车身，保留驾驶员一侧。九幅图使用相同视角和 0–1,250 mm 合位移色标，便于对照前舱压溃、方向盘和座椅的移动。

汇总半车 30 个预测时刻的有效节点，三维位置 RMSE 为 MezSolver **2.219 mm**、GeoTransolver **7.777 mm**。MezSolver 在全部 30 帧的半车位置 RMSE 均较低。[半车逐帧数据](docs/benchmarks/yaris-1214/half-section.csv)

### 两个车速下的误差分布

下表和曲线对比整车三维位置 RMSE 最低的两个模型。表中的 P95 和 P99 分别是每个车速下全部 30 帧有效节点三维位置误差的第 95 和第 99 百分位数。曲线图则逐帧计算各项指标。

| 车速 (km/h) | 模型 | 合位移<br>RMSE (mm) | 位置<br>RMSE (mm) | 平均点距<br>(mm) | P95<br>(mm) | P99<br>(mm) | 超过 10 mm<br>占比 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0 | MezSolver | **1.099** | **2.286** | **1.464** | **4.407** | **7.613** | **0.444** |
| 46.0 | GeoTransolver | 6.775 | 7.756 | 5.738 | 15.456 | 25.744 | 13.503 |
| 57.6 | MezSolver | **2.884** | **4.369** | **2.919** | **8.046** | **15.622** | **3.213** |
| 57.6 | GeoTransolver | 9.397 | 10.715 | 8.331 | 21.247 | 33.013 | 27.736 |

![逐帧对比整车合位移 RMSE、三维位置 RMSE 和点距 P95](docs/benchmarks/yaris-1214/figures/focus-errors.png)

在 57.6 km/h 下，与 GeoTransolver 相比，MezSolver 在 X、Y、Z 三个方向的 RMSE 分别降低 68.87%、22.27% 和 42.63%。三维位置误差超过 20 mm 的节点帧占比，MezSolver 为 0.415%，GeoTransolver 为 5.953%。

[四种模型误差汇总](docs/benchmarks/yaris-1214/focus-errors.csv) · [逐帧误差](docs/benchmarks/yaris-1214/focus-time.csv) · [部件数据](docs/benchmarks/yaris-1214/focus-parts.csv)

### 前保险杠横梁与前盖板变形

以下云图均按真实比例显示 150 ms 时的变形，左列为 46.0 km/h，右列为 57.6 km/h。前保险杠横梁位于保险杠外皮后方。前盖板云图展示完整的前盖外板。

#### 前保险杠横梁的合位移

在 150 ms 时，MezSolver 在 46.0 km/h 和 57.6 km/h 下的横梁合位移 RMSE 分别为 1.276 mm 和 1.971 mm。

![46.0 km/h 和 57.6 km/h 下前保险杠横梁的合位移云图，150 ms](docs/benchmarks/yaris-1214/figures/beam-displacement.png)

#### 前保险杠横梁的局部折角

颜色表示二面角相对初始网格的变化幅度，色标范围为 0–30°。计算 RMSE 时，在 5,408 条共边上逐一比较模型预测与有限元仿真的有符号折角变化量。超过 30° 的数值仍按实际值计入统计。

![46.0 km/h 和 57.6 km/h 下前保险杠横梁的局部折角变化，150 ms](docs/benchmarks/yaris-1214/figures/beam-angles.png)

#### 前盖板变形云图

前盖外板按合位移着色，各行共用 0–400 mm 的色标。

![46.0 km/h 和 57.6 km/h 下完整前盖外板的合位移与变形轮廓，150 ms](docs/benchmarks/yaris-1214/figures/hood-displacement.png)

在 46.0 km/h 下，前盖外板合位移 RMSE 分别为 MezSolver **4.077 mm**、GeoTransolver 9.869 mm。在 57.6 km/h 下，分别为 **5.949 mm** 和 13.226 mm。

[横梁折角有符号误差](docs/benchmarks/yaris-1214/figures/beam-error.png) · [前盖板分方向位置误差](docs/benchmarks/yaris-1214/figures/hood-error.png) · [各工况折角指标](docs/benchmarks/yaris-1214/bend-comparison.csv)

### 不同车速下的部件变形轮廓

同一行从左到右依次为 **40.2、46.0、57.6 km/h** 下同一部件在 **150 ms** 的变形轮廓。深色虚线为 FE，绿色为 MezSolver，蓝色为 GeoTransolver。每行共用相同的车辆坐标范围，保留部件的移动、转动和弯曲。

![四个部件在三种碰撞车速下的实际变形轮廓，FE 与两种模型对比](docs/benchmarks/yaris-1214/figures/material-sections.png)

三种车速中，前盖外板剖面的最低点出现在 46.0 km/h，FE、MezSolver 和 GeoTransolver 的高度分别为 806.9、809.8 和 810.6 mm。

四个部件在 12 个测试车速下共得到 48 组剖面。与 GeoTransolver 相比，MezSolver 的剖面位置 RMSE 在 **44 组**中更低，去平移形状 RMSE 在 **46 组**中更低。

**各部件在 12 个车速下的轮廓**　[前盖外板](docs/benchmarks/yaris-1214/figures/profiles/hood-outer.png) · [前盖内板](docs/benchmarks/yaris-1214/figures/profiles/hood-inner.png) · [前保险杠外皮](docs/benchmarks/yaris-1214/figures/profiles/front-fascia.png) · [前保险杠横梁](docs/benchmarks/yaris-1214/figures/profiles/bumper-beam.png)

[评估方法与统计结果](docs/benchmarks/yaris-1214/README.md#不同车速下的部件变形轮廓) · [48 组剖面数据](docs/benchmarks/yaris-1214/section-candidates.csv)

### 横梁与前盖弯折区的时序变化

时序曲线展示前保险杠横梁和前盖板中央弯折区在 30 帧内的折角误差。右侧图按碰撞车速排列全部 12 个测试工况，突出标记了 46.0 km/h 和 57.6 km/h 两列。

![前保险杠横梁与前盖板中央弯折区的逐帧折角误差及 12 个测试工况对比](docs/benchmarks/yaris-1214/figures/bend-history.png)

[逐帧折角数据](docs/benchmarks/yaris-1214/selected-angle-time.csv) · [逐工况对比](docs/benchmarks/yaris-1214/bend-comparison.csv)

### 时序误差演化

![整车合位移、三维位置、前盖外板位置和整体倾角的误差随时间变化](docs/benchmarks/yaris-1214/figures/errors-vs-time.png)

## 安装模型

使用 Python 3.11 至 3.14 及与硬件匹配的 PyTorch，在独立虚拟环境中从本仓库根目录执行。为避免与其他项目混用模型，以下命令使用新的 PhysicsNeMo 目录。

加权 METIS 分区和 CUDA 融合扫描的安装方法见[可选依赖说明](docs/optional-dependencies.md)。[分区精度与复现记录](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#stretch-precision-and-replay)列出了刚体平移测试和 5,055 区网格的逐字节校验结果。

整车训练所需的[辅助模块](examples/vehicle_crash/training/mezsolver_training/)和[依赖清单](examples/vehicle_crash/requirements.txt)均位于汽车案例内。启动器会把训练源码和配置保存到每次运行的快照中。续训时请使用该任务保存的脚本和对应版本的模型。训练数据的目录结构、字段和单位见[数据布局](examples/vehicle_crash/training/README.md#vehicle-data-layout)。

```bash
git clone https://github.com/NVIDIA/physicsnemo.git ../physicsnemo-mezsolver
git -C ../physicsnemo-mezsolver checkout f894513090064ca1181f074c5e7a4ce454de4a14
cp -R physicsnemo/experimental/models/MezSolver ../physicsnemo-mezsolver/physicsnemo/experimental/models/
python -m pip install -e ../physicsnemo-mezsolver
python -m pip install -r examples/vehicle_crash/requirements.txt
python -m pip install pytest
python -c "from physicsnemo.experimental.models.MezSolver.model import PartitionAutoencoder, TemporalPredictor"
python -c "from physicsnemo.experimental.models.MezSolver.training.trajectory import predict_trajectory"
```

## 运行检查

先运行模型与整车案例的回归测试和三阶段训练自检。如果只需复算 v4 指标，使用 Python 3.11 或更高版本直接运行最后一条命令即可。它读取验证集和测试集各 360 帧的统计记录，无需权重、原始仿真数据或 GPU。

```bash
python -m pytest -q test/experimental/models/MezSolver examples/vehicle_crash
python examples/vehicle_crash/training/run_all.py check
python examples/vehicle_crash/inference/verify_release.py --benchmark docs/benchmarks/yaris-1214/metrics-v4
```

要复核上方四种模型对比中 MezSolver 的历史基准，请明确选择 [v3](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3)。

```bash
python examples/vehicle_crash/inference/verify_release.py --release v3 --benchmark docs/benchmarks/yaris-1214
```

[共享模型及 CPU 预测校验](examples/vehicle_crash/README.md#check-the-shared-model-and-cpu-prediction) · [历史标签转换记录](examples/vehicle_crash/reference/parity.json)

参见[许可证](LICENSE.txt)和[第三方声明](THIRD_PARTY_NOTICES.md)。
