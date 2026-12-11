# 数据集下载与使用

GitHub 保存源码、配置、固定划分名单和少量展示图片。完整 RGB 数据、参考相机、权重、深度数组和训练 checkpoint 放在本机的忽略目录中；克隆仓库不会下载这些资源。

## 1. 获取原始数据

### 课程三个场景

向课程提供方获取本项目使用的 `Project4.zip`。仓库没有这个课程子集的公开下载链接。公开 Waymo、DL3DV 或 RealEstate10K 的任意片段不能直接替代已登记的课程子集。

```bash
mkdir -p data/raw/course
unzip /path/to/Project4.zip -d data/raw/course
```

解压后的入口应为：

```text
data/raw/course/
├── 405841/FRONT/{rgb,calib,gt,gt_old}/
├── DL3DV-2/{rgb,intrinsics.json,cameras.json}
└── Re10k-1/{images,intrinsics.json,cameras.json}
```

原始 PNG 数量分别为 Waymo 199、DL3DV 306、Re10k 279。`calib` 和 `intrinsics.json` 用于像素预处理；`gt`、`gt_old` 和 `cameras.json` 仅供独立参考评价。

### Mip-NeRF 360 九个场景

官方来源：[Mip-NeRF 360 项目页](https://jonbarron.info/mipnerf360/)，其中提供两部分数据。使用原始发布包，保留其 `images_2/`、`images_4/` 和 `sparse/0/` 目录。

```bash
mkdir -p data/downloads data/raw/mipnerf360
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  curl --noproxy '*' -fL --retry 3 -C - \
  https://storage.googleapis.com/gresearch/refraw360/360_v2.zip \
  -o data/downloads/360_v2.zip
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  curl --noproxy '*' -fL --retry 3 -C - \
  https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip \
  -o data/downloads/360_extra_scenes.zip
```

两个压缩包合计约 17.02 GB，解压还需额外空间。以下为原始发布包的记录校验值，下载后先核对：

| 文件 | 字节数 | MD5 |
|---|---:|---|
| `360_v2.zip` | 12535427936 | `cef2ef3aeaf0c062dbe65130bc249870` |
| `360_extra_scenes.zip` | 4488140217 | `44f434fc32391c2d0be9bcd15f22bd6a` |

```bash
md5sum data/downloads/360_v2.zip data/downloads/360_extra_scenes.zip
unzip data/downloads/360_v2.zip -d data/raw/mipnerf360
unzip data/downloads/360_extra_scenes.zip -d data/raw/mipnerf360
```

最终每个场景直接位于 `data/raw/mipnerf360/<scene>/`。Bicycle、flowers、garden、stump、treehill 使用发布包的 `images_4/`；bonsai、counter、kitchen、room 使用 `images_2/`。准备脚本会核对文件名和分辨率，不能通过改名或重新缩放替代原始像素。

上游 i3dgs 的 [下载脚本](../third_party/i3dgs/scripts/download_datasets.py) 也包含它自己的处理版数据集，但本项目的九场景配置以上述原始发布包和提交的固定名单为准。

## 2. 在 CPU 上准备 Full/Sparse 输入

使用 Python 3.10+，准备环境需要 NumPy、Pillow 和 OpenCV；相应历史版本见 [environment/recorded/geoquery.txt](environment/recorded/geoquery.txt)。下面命令只生成新的数据目录，不运行训练，也不修改已有实验目录。

```bash
python3 scripts/data/prepare_dataset.py \
  --cohort course --raw-root data/raw/course \
  --output data/prepared/course

python3 scripts/data/prepare_dataset.py \
  --cohort mipnerf360 --raw-root data/raw/mipnerf360 \
  --output data/prepared/mipnerf360 \
  --reference-output data/reference/mipnerf360
```

默认处理所选数据组的全部场景；追加 `--scene Re10k-1` 或 `--scene bicycle` 可以先准备单个场景。脚本拒绝覆盖已有场景或参考文件。输出为：

```text
data/prepared/<cohort>/<scene>/
├── full/images/          全部固定输入 RGB
├── sparse/images/        固定稀疏输入 RGB
├── evaluation/images/    固定共同测试 RGB，仅供评价
├── test_names.txt
└── manifest.json         名单、分辨率、逐文件 SHA256 与预处理记录
```

课程 Waymo 按原流程使用原始标定进行 Brown–Conrady 去畸变、主点居中及 OpenCV `INTER_AREA` 半分辨率缩放；DL3DV/Re10k PNG 和 Mip 发布的降采样图像按字节复制。课程 Part 1 继续由原运行器独立处理原始 RGB，其 Waymo 预处理与 Part 2 不同，不应混用 Part 2 的缩小图像。

所有输入和测试身份取自 [protocols/splits/](../protocols/splits/)，不根据重建成功的相机重新抽样：

| 数据组 / 场景 | Full | Sparse | Part 2 共同测试 |
|---|---:|---:|---:|
| 课程 Waymo-405841 | 199 | 20，stride 10 | 20 |
| 课程 DL3DV-2 | 306 | 11，stride 30 | 36 |
| 课程 Re10k-1 | 279 | 10，stride 30 | 32 |
| Mip bicycle | 194 | 16 | 25 |
| Mip bonsai | 292 | 16 | 37 |
| Mip counter | 240 | 16 | 30 |
| Mip flowers | 173 | 16 | 22 |
| Mip garden | 185 | 16 | 24 |
| Mip kitchen | 279 | 16 | 35 |
| Mip room | 311 | 16 | 39 |
| Mip stump | 125 | 16 | 16 |
| Mip treehill | 141 | 16 | 18 |

Mip 的 `data/reference/mipnerf360/<scene>.json` 指向原始 `sparse/0`，记录参考文件哈希和评价内参。该参考仅用于评价，不进入无位姿初始化；这些相机是 SfM 参考估计，尺度不是米。移动原始数据后应重新生成参考 JSON，或设置复现指南中的 `reference_prefix_map`。

## 3. 配置本机路径并运行

首次使用时复制 [路径模板](../configs/paths.example.yaml) 为 `configs/paths.local.json`，将下面四个字段填写为本机的**绝对路径**，并填写对应的 Python 环境、权重和 COLMAP 位置：

| 字段 | 指向的目录 |
|---|---|
| `data.course_raw` | `data/raw/course` |
| `data.course_prepared` | `data/prepared/course` |
| `data.mip_prepared` | `data/prepared/mipnerf360` |
| `data.mip_reference` | `data/reference/mipnerf360` |

```bash
cp configs/paths.example.yaml configs/paths.local.json
# 编辑 configs/paths.local.json，设置本机绝对路径。

# 查看执行计划；此命令不需要数据、权重或 GPU。
python3 scripts/part2/run.py \
  --config configs/part2/course/Re10k-1_sparse.json \
  --paths configs/paths.local.json --output runs/re10k_sparse --dry-run

# 在 CPU 上准备原生后端。
python3 scripts/data/prepare_runtime.py \
  --part part2 --profile course --output runtime/backends/course

# 数据、模型和环境就绪后，在 GPU 分配中执行。
python3 scripts/part2/run.py \
  --config configs/part2/course/Re10k-1_sparse.json \
  --paths configs/paths.local.json --output runs/re10k_sparse
```

Part 1 的 Mip VGGT 示例见 [README](../README.md#reproduce-or-extend-experiments)。新实验使用新的输出目录；原始数据、准备数据和模型权重均不提交到 Git。

## 4. Part 3 需要的附加资源

上述脚本只准备 Part 1/2 的 RGB 输入和评价参考。Part 3 还需要准确匹配的稀疏原生模型、`training.json`、独立参考深度、目标相机计划，以及含优化器和 RNG 状态的共同 R0；这些资源和预训练权重没有随 GitHub 发布。

已有完整输入/R0 包时，使用 [prepare_part3.py](../scripts/data/prepare_part3.py) 为新配置重新绑定资源。它依赖已有包，不会从 RGB 自动补齐深度或 R0。外部结果模型索引见 [external_models_part3.json](provenance/external_models_part3.json)，完整配置和准备边界见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md#part3)。仅有最终 PLY 不能精确续训，也不应把历史 CPU 检查回执复制给不同源码或输入。
