# MetricReplay

[English](README.md)

**找出让两种异常检测模型排名反转所需的最少一组评分规则。** MetricReplay 固定两组已保存的像素级预测与真值掩码，用两套评分协议允许的规则组合重新计算 AU-PRO。结果可以导出为 JSON 并复跑校验，也可以生成包含分数和曲线的独立 HTML 报告。

## 运行演示

从仓库根目录运行以下命令。需要 Python 3.10 或更新版本。

```sh
python -m pip install .
metricreplay audit examples/joint_flip/study.json --json report.json --html report.html
metricreplay verify examples/joint_flip/study.json report.json
```

内置合成样例包含两张图、四个缺陷区域和 100 个背景像素。单改任意一条规则，模型 A 都领先。两条规则一起改，模型 B 才反超。可以直接查看[演示报告](examples/joint_flip/report.html)。

| 从目标协议替换的规则 | 模型 A | 模型 B |
| --- | ---: | ---: |
| 无 | **0.89166667** | 0.50000000 |
| 误报率上限从 0.30 改为 0.05 | **0.60000000** | 0.25000000 |
| 从各缺陷区域等权改为各缺陷图像等权 | **0.81666667** | 0.66666667 |
| 同时替换两条 | 0.40000000 | **0.50000000** |

演示数据由项目生成，预期分数可手算。项目的出发点是一个公开历史案例。Anomalib issue #3718 报告称，在 MVTec AD 的 `bottle` 类别上，使用相同的异常图和掩码，只更换 AU-PRO 的实现，EfficientAD-M 与 PatchCore 就交换了名次。历史案例使用单独的 13.5 GB 数据归档，issue 未附确切的复现脚本。[历史结果](https://github.com/open-edge-platform/anomalib/issues/3718) · [公开异常分数图](https://zenodo.org/records/10523601)

## 使用自己的预测数据

准备两个模型在同一批测试图像上的像素级异常分数和对应的二值掩码。掩码用 `1` 表示缺陷，用 `0` 表示背景。`full_frame` 表示分数图与掩码对应同一完整画面。若模型做过裁剪、填充或坐标变换，应在打包之前将分数图对齐到相同视野。覆盖相同画面的分数图可以使用不同于掩码的分辨率。

### 从单张数组打包

把分数图和掩码各自保存为二维 `.npy` 数组。CSV 以唯一的样本 ID 对应类别、掩码和两个模型的分数图。文件路径相对于 CSV 所在目录。

```csv
id,category,mask,left,right
bottle-000,bottle,masks/bottle-000.npy,model-a/bottle-000.npy,model-b/bottle-000.npy
```

```sh
metricreplay pack samples.csv study_dir --name NAME --left-label A --right-label B
```

`pack` 需要一个尚未创建的输出目录。在生成的 `study_dir/study.json` 里设置基准协议 `baseline` 和目标协议 `target`，再用 `metricreplay audit` 检查这份配置。请纳入实际评测使用的正常样本和缺陷样本。

### 直接导入 NPZ

两个模型和真值掩码各用一个 `.npz` 文件。三个文件中的数组键均须与 `samples` 的样本 ID 完全一致。掩码须为二值，异常分数须为有限数值，分数越高表示越异常。配置里的文件路径相对于配置文件所在目录。要用随附数据试跑，把下面的配置保存为 `examples/joint_flip/study-npz.json`，再运行 `metricreplay audit examples/joint_flip/study-npz.json`。

```json
{
  "schema_version": 1,
  "name": "Two rules change the winner",
  "models": {"A": "a.npz", "B": "b.npz"},
  "masks": "masks.npz",
  "samples": {"one-defect": "fixture", "three-defects": "fixture"},
  "geometry": "full_frame",
  "baseline": {
    "resize": "bilinear",
    "connectivity": 4,
    "region_weighting": "region",
    "fpr_limit": 0.30,
    "interpolation": "linear"
  },
  "target": {
    "resize": "bilinear",
    "connectivity": 4,
    "region_weighting": "image",
    "fpr_limit": 0.05,
    "interpolation": "linear"
  }
}
```

| 规则 | 可选值及作用 |
| --- | --- |
| `resize` | 使用 `nearest` 最近邻或 `bilinear` 双线性插值，把分数图调整到掩码尺寸。 |
| `connectivity` | 使用 `4` 邻接或 `8` 邻接来定义真值缺陷的连通区域。 |
| `region_weighting` | `region` 让每个缺陷区域等权。`image` 让每张含缺陷的图像等权，图像的权重再均分给它的缺陷区域。 |
| `fpr_limit` | 在 `(0, 1]` 内选择背景像素误报率的积分上限。 |
| `interpolation` | `linear` 连接相邻曲线点，`step` 在两点之间使用左侧曲线值积分。 |

评测把一个类别里所有背景像素合在一起计算误报率。评分使用 `float64` 表示分数图。整数数组和扩展精度浮点数组中的每个值都必须能无损转成 `float64`。评测遍历实际出现的分数阈值，同分像素同时纳入预测。每类先算 PRO 曲线在指定误报率范围内的面积，再除以该范围的上限。总分是各类别等权平均。每个类别都需要背景像素和至少一个缺陷区域。

可选字段 `forbidden` 是一组只填写部分规则的对象。组合同时匹配其中一个对象列出的全部字段时，就会被排除。两套端点协议都必须合法。可选字段 `margin` 是绝对分差容差，默认为 `1e-9`。审计保留配置中写入的十进制数值，分差绝对值小于或等于容差时视为平局。总体或单类别的分差接近这一边界时，审计会用精确的有理数运算重算分差，再确定排名。HTML 报告沿用这些判定。实际分差很小时，两个分数可能显示为相同的值。若 JSON 凭证中的 `study.margin` 舍入了原始容差，凭证会用 `study.margin_decimal` 以文本保留精确值。

## 理解结果与命令返回值

搜索只处理两份协议之间有差异的字段，每个字段只采用两份协议中声明的值。「最少」适用于这份预测与掩码以及本次搜索的合法组合。报告记录实际计算过的组合和所有并列最小的反转配置，也会单独标明基准协议下的平局。请把 JSON 报告与原始 `study.json`、NPZ 文件一起保存。`verify` 会重算结果，并核对输入哈希及报告记录的 NumPy 和 SciPy 版本。

`audit` 省略输出参数时会在终端打印完整 JSON。接入 CI 时可加 `--fail-on-flip`，让排名反转触发检查失败。退出码 `0` 表示操作完成。退出码 `1` 表示按要求发现了反转，或 `verify` 发现报告不匹配。退出码 `2` 表示遇到输入、运行或输出错误。

## 开发与测试

```sh
python -m pip install .
python -m unittest discover -s tests -v
```

[原创性核对](docs/PRIOR_ART.md)记录了已查到的公开先例以及项目可主张的差异。项目采用 [MIT 许可证](LICENSE)。
