# 传统老代码（24年手打代码）｜车牌识别 YOLOv5

基于 YOLOv5 和 LPRNet 开发的中文车牌识别桌面程序。2024 年用 Python 和 Tkinter 写了这个小工具，把传统图像处理和目标检测放在同一个窗口里，方便用同一张照片对比两种定位方法。

![车牌识别系统启动界面，默认选中快速识别](docs/main.png)

*原版主窗口截图。截图时跳过了模型加载，展示的是选择图片前的状态。*

## 试一张照片

从项目根目录启动程序，选好模式，点击「选择图片」，打开 [plate_testdata/b1.jpg](plate_testdata/b1.jpg)。窗口下方会显示车牌区域、字符分割图、识别结果和耗时。

| 模式 | 车牌定位方法 | 适用场景 |
| --- | --- | --- |
| 快速识别 | OpenCV 边缘检测、形态学处理和蓝色筛选 | 背景简单、蓝牌清晰的照片 |
| 精准识别 | YOLOv5 检测车牌框 | 背景复杂或车牌位置变化较大的照片 |

两种模式都把裁出的整块车牌缩放到 94 × 24，再交给 LPRNet 识别。窗口里的七格字符分割只用于展示。

## 运行

建议在带 Tkinter 的 Python 3.10 独立环境里尝试。两个[模型权重](weights/)已随仓库提供，运行桌面程序无需解压训练集。

```bash
python -m pip install -r requirements.txt
python main.py
```

这是 2024 年的源码存档。依赖清单按旧版接口整理，尚未在全新环境中完成两种模式的端到端验证。原版使用 Pillow 10 之前的接口，取消选图或未检出车牌时可能报错。仅加载可信来源的 PyTorch 权重。

## 数据集与训练

**[下载 LPRNet 数据包](https://github.com/FlavorFiesta/Chinese-LPR-YOLOv5-LPRNet/raw/refs/heads/main/datasets/LPRNet.zip)** · [查看训练代码](training/) · [CCPD 官方下载与标注说明](https://github.com/detectRecog/CCPD)

| LPRNet 数据 | 图片数 | 解压后的相对路径 |
| --- | ---: | --- |
| 训练 | 40,999 | git_plate/train_plate |
| 验证 | 517 | git_plate/val_verify |
| 测试 | 1,001 | data/test |

在仓库根目录执行以下命令，将数据解压到训练脚本所用的目录。文件名包含车牌标签，请保留原名。原版训练和测试脚本默认使用 CUDA。

```bash
python -m zipfile -e datasets/LPRNet.zip training
cd training
python test_LPRNet.py --pretrained_model ../weights/LPRNet__iteration_24500_2.pth
```

**CCPD 仅提供官方链接。** YOLOv5 当年的训练配置指向 CCPD2019，本仓库未收录这套检测数据及其原始划分。CCPD2020 的新能源绿牌数据也可从上面的官方项目获取。仓库中的 LPRNet 压缩包是用于字符识别的车牌裁剪图，不能直接当作 YOLOv5 整车检测训练集。

## 代码来源

- [Ultralytics YOLOv5 v6.0](https://github.com/ultralytics/yolov5/tree/v6.0) 提供目标检测代码，保留 [GPL-3.0 许可](third_party/YOLOv5-GPL-3.0.txt)。
- [LPRNet_Pytorch](https://github.com/sirius-ai/LPRNet_Pytorch) 提供字符识别实现，本项目调整了数据读取和推理流程，保留 [Apache-2.0 许可](third_party/LPRNet-Apache-2.0.txt)。

本仓库暂未为原创部分另设许可。第三方代码沿用各自的许可条款。图片数据的来源与使用条件需另行核实。
