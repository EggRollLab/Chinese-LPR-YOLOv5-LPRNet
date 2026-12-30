# 基于 OpenCV + YOLOv5 + LPRNet 的车牌识别系统｜Python 毕业设计｜含源码、数据集、训练模型及 GUI 界面

> 传统老代码（24年毕业论文手打代码）

当年做毕业设计时，我想在同一个窗口里对比两种车牌定位方法。OpenCV 和 YOLOv5 负责找出车牌的位置，LPRNet 负责读出车牌号。

- **快速定位（快速识别）** 用 OpenCV 做边缘检测和蓝色筛选——主要是为了水论文。
- **精准定位（精准识别）** 用 YOLOv5 检测车牌。检测模型的训练集和测试集来自公开数据集 [CCPD2019](https://github.com/detectRecog/CCPD)。
- **字符识别** 两种模式都把裁好的整块车牌交给 LPRNet。用到的[训练、验证和测试图片](datasets/LPRNet.zip)也放在这个仓库里了。

## 软件主界面

![车牌识别系统启动界面，默认选中快速识别](docs/main.png)

*原版 Tkinter 启动窗口，截图时跳过了模型加载。*

点击「选择图片」，打开 [plate_testdata/b1.jpg](plate_testdata/b1.jpg)。切换模式后重新打开同一张图，就能对比两种方法的定位结果和耗时。下方的七格字符分割仅用于展示，LPRNet 读取的是缩放到 94 × 24 的整张车牌图。

## 2024 年的开发环境

原项目使用 Windows 64 位，PyCharm 里的环境名是 `pytorch181`。最终版的项目配置和编译缓存能确认 Python 3.8。下表根据使用同名环境的旧版打包文件和 YOLOv5 依赖清单还原，供复现时参考。

| 组件 | 当时的版本 |
| --- | --- |
| Python | 3.8.19 |
| OpenCV | 4.1.2（依赖清单写的是 `opencv-python==4.1.2.30`） |
| PyTorch | 1.8.1+cu111 |
| torchvision | 0.9.1+cu111 |
| PyTorch 对应的 CUDA 版本 | 11.1 |
| NumPy / Pillow | 1.18.5 / 7.1.2 |
| Matplotlib / pandas | 3.2.2 / 1.1.4 |
| SciPy / requests | 1.4.1 / 2.23.0 |

## 运行

仓库的 [requirements.txt](requirements.txt) 是后来为 Python 3.10 整理的依赖清单，与上表版本不同。建议单独建一个环境试跑。旧版 YOLOv5 在精准模式下会检查这个文件，可能自动安装不匹配的依赖。两个[模型权重](weights/)已随仓库提供，运行桌面程序无需解压训练集。

在带 Tkinter 的 Python 3.10 环境中，可从仓库根目录尝试运行以下命令。

```bash
python -m pip install -r requirements.txt
python main.py
```

这是 2024 年的源码存档。尚未在全新环境中完成两种模式的端到端验证。原版使用 Pillow 10 之前的接口，取消选图或未检出车牌时可能报错。仅加载可信来源的 PyTorch 权重。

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
