# 四帧像素位移实拍 · 原生全色解拜尔数据集

[下载主集](https://github.com/y-g-jiang/PixelShift-Pieces-Without-Artifact-PixelShift2000/releases/tag/native-v1) · [样本索引](index.csv) · [三色复核报告](report/核查结论与方法.md) · [全部原片散点](report/原片_109组全量散点.png) · [额外相机样本](extra/)

每个原生像素都保留实测的红、两路绿、蓝。只按计划的整像素位移拼合四次曝光，没有插值、亚像素矫正、超分辨率、白平衡、降噪或锐化。仓库名沿用 PixelShift2000，主集实际来源为 **PixelShift200**。

| 用途 | 拍摄组数 | 384 × 256 | 144 × 104 | 合计 |
|---|---:|---:|---:|---:|
| 训练 | 83 | 3,636 | 1,503 | 5,139 |
| 留出测试 | 5 | 234 | 245 | 479 |

额外提供 A7R IV 的 7 块和 A7R III 的 4 块，独立存放。全部共 **5,629 块**。数量按图块计，同组不同网格可能重叠。主集以原片编号隔离，005、010、013、049、098 全组留作测试。此处重新裁切过，分数不能直接同原论文的测试表比较。

## 怎么读取

获取仓库后，把发布页的 11 个 PS 分包直接解压到仓库根目录。分包按原片编号排列，保留 train 和 test 目录。仅需 NumPy 即可运行 [load.py](load.py)。每块为 H × W × 4 的 uint16 数组，通道顺序为 R、Gr、Gb、B。主集黑电平 512，白电平 16383。

~~~python
from load import samples

row, bayer, rgb = next(samples("train"))
print(row["file"], row["key"], bayer.shape, rgb.shape)
~~~

例程按第一帧的真实采样位置取单帧输入，目标绿色取两路绿色的线性平均。减黑归一化后保留负值。输入和目标共享部分采样，评估降噪性能时要考虑噪声相关性。索引的 x、y 是第一帧的零起算存储坐标，左上角颜色取决于奇偶性。相对于第一帧，四帧读取偏移按 (行, 列) 依次为 (0,0)、(-1,0)、(-1,1)、(0,1)。裁切或翻转时需同步更新色阵列相位。

## 哪些区域入选

1. 对 109 组原片的 20,928 个大窗做初筛，取绿色六对帧可复核、最大残差不超过 0.10 原生像素的 4,735 个大窗。另取原发布裁剪的 5,500 个小窗和全幅网格的 5,232 个小窗。索引 origin 的 large、crop 加序号、grid 分别对应这三种来源。
2. 每个候选窗独立估计三色的六对帧位移。要求结构可测、各平面近饱和比例低于 1%、位移闭合，绿色最大位移所在帧对还要求红蓝向量与绿色相符。**每种颜色的六对最大位移，以及每次曝光内两路绿的表观偏移，均不超过 0.10 原生像素**。数值保留五位小数后判定。相同原片相同坐标和尺寸仅计一次。
3. 主集按原片校验 SHA-256 并核对拍摄组、帧序，逐点比对拼合结果。安装 NumPy 和 opencv-python-headless 后运行 `python verify.py`，可从交付数组复核哈希、分组与位移。索引哈希针对小端、行优先的四通道原始字节。

这个门槛约束的是窗口估计值。曝光内共同模糊、局部运动、光学像差、噪声和估计误差仍可能存在。纹理和亮度筛选会改变样本分布。报告中 28/200 指原训练裁剪里多处检出至少 0.25 像素的比例，不能把其余 172 张都当作合格真值。

![原发布裁剪三色复核](report/全体220张样片的三色复核散点.png)

[早期绿色测量说明](report/读图与核查说明.md) · [逐张复核表](report/逐张复核结果.csv) · [逐窗口三色表](report/逐窗口三色测量.csv) · [合成误差对照](report/合成对照.csv)

## 来源与使用范围

- 主集来自 Guocheng Qian 等人的 [PixelShift200](https://huggingface.co/datasets/guochengqian/PixelShift200/tree/ae9ab96dc7958cfe7ac4afa03e7dfb045c831b4a)，依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。此处重新筛选、裁切并拼合未经颜色处理的感光值。[原片清单和哈希](report/source_manifest.json)
- [A7R III](extra/A7R3.npz) 来自 [raw.pixls.us](https://raw.pixls.us/) 的 CC0 样本 3251–3254。
- [A7R IV](extra/A7R4.npz) 来自 [DPReview 工作室样片](https://www.dpreview.com/articles/6511457983/high-resolution-sony-a7r-iv-pixel-shift-images-added-to-studio-scene-sample-gallery-updated/)。只提取同一行列相位的四帧，7 块互不重叠。原图权利归原权利人，未确认开放训练或再分发许可，单列供研究核查，主集加载器不会读取。
- 两组额外样本均先经绿色频域与空间复核，再按同一三色门槛筛选。对应 JSON 按数组键记录原生存储坐标、相位、位移和哈希。额外样本按拼合网格编号，与主集第一帧坐标约定有别。

完整报告包包含原片与发布裁剪的逐图位置、逐窗口测量和复核明细。[绿色全图调查](https://github.com/y-g-jiang/PixelShift-Pieces-Without-Artifact-PixelShift2000/releases/download/native-v1/report-green.zip) · [三色独立核验](https://github.com/y-g-jiang/PixelShift-Pieces-Without-Artifact-PixelShift2000/releases/download/native-v1/report-rgb.zip) · [主集分包 SHA-256](SHA256SUMS)
