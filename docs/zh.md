# 合作者改图指南

在[首页图表](../README.md#manuscript-figures)按缩略图确认版本。点击缩略图看原图，点击 Code 看绘图脚本，Table 看表格，All files 看相应目录。用图旁边的短名选择重绘目标。

## 以图 6 为例

[下载源码压缩包](https://github.com/gaoshuojie6/GAIN/archive/refs/heads/master.zip)并解压，或用 Git 克隆仓库。打开终端，进入包含 `reproduce_figures.py` 的目录。以下命令适用于 macOS 和 Linux，建议使用 Python 3.11–3.13。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_figures.py fig06 rev06
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境。改图只用 CPU。绘图依赖装一次即可。

1. 对照 `build/fig06.pdf` 和 `build/rev06.pdf`。前者对应现稿，后者加入无同化预报曲线。
2. 若调整现稿图例，打开 [fig06/render.py](../figures/fig06/render.py)，定位 `ARM_NAMES`。若调整新版，打开 [rev06/Figure6.py](../figures/rev06/Figure6.py)。保留输入数据、变量名和统计口径。
3. 保存改动，再运行 `python reproduce_figures.py fig06` 或 `python reproduce_figures.py rev06`。检查新文件和终端是否显示成功。原图保存在各目录的 reference 文件中。
4. 提交修改时附上图号、分图、改动前后的效果和使用的命令。没有写权限的合作者可以从自己的 Fork 提交 Pull Request，或在 [Issues](https://github.com/gaoshuojie6/GAIN/issues/new) 贴图说明。

## 容易混淆的版本

| 目标 | 命令参数 | 说明 |
| --- | --- | --- |
| 现稿图 1 | `fig01` | 编辑 TikZ 源文件，需 pdfLaTeX |
| 新版图 1 | `rev01` | 编辑 [labels.csv](../figures/rev01/labels.csv)。保留 id 和 original，在 replacement 写英文，dx 和 dy 按点向右、向上移动，size 调字号。保留默认值即可导出原图。原作者的绘图程序未随 PDF 提供，流程箭头和公式无法通过此表调整 |
| 现稿图 4 与复验 | `fig04`、`rev04` | 同一脚本，观测噪声分别为 0 和 3% |
| 现稿图 5 | `fig05` | 需 pdfTeX 将成图缩放至 168 mm |
| 现稿图 8 与更新版 | `fig08`、`rev08` | 更新版按同化时次展示物理平衡诊断 |
| 现稿图 9 | `fig09` | 流依赖增益与权重 |
| 候选冷启动图 | `cold10` | 旧文件名含 Figure9，仅 10/24 个配对案例完成出图 |
| 补充图 | `S1` | 三部分循环诊断，输出 PNG |
| GFS 单例 | `gfs` | 2024 年 5 月 14 日 00–05 UTC，单次起报 |

许多图直接使用 CSV。地图和集合分布还需要同目录的 NetCDF、NPZ 或 JSON。改图时保留完整仓库结构。修改统计结果时请单独说明数据来源、样本范围、单位和处理方法。
