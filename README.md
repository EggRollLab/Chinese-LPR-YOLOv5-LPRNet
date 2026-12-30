# 基于 OpenCV + YOLOv5 + LPRNet 的车牌识别系统｜Python 毕业设计｜含源码、数据集、训练模型及 GUI 界面

> 传统老代码（24年毕业论文手打代码）

当年做毕业设计时，我想在同一个窗口里对比两种车牌定位方法。OpenCV 和 YOLOv5 负责找出车牌的位置，LPRNet 负责读出车牌号。

- **快速定位（快速识别）** 用 OpenCV 做边缘检测和蓝色筛选（目前只做了蓝色车牌的识别）——主要是为了水论文。
- **精准定位（精准识别）** 用 YOLOv5 检测车牌。检测模型的训练集和测试集来自公开数据集 [CCPD2019](https://github.com/detectRecog/CCPD)。
- **字符识别** 两种模式都把裁好的整块车牌交给 LPRNet。用到的[训练、验证和测试图片](datasets/LPRNet.zip)也放在这个仓库里了。

## 软件主界面

![精准识别模式下的主界面，展示原图、车牌定位、字符分割和识别结果](docs/recognition.png)

*精准识别示例，车牌号为鲁LD9016，本次识别耗时 0.401 秒。*

点击「选择图片」，打开 [plate_testdata/b1.jpg](plate_testdata/b1.jpg)。切换模式后重新打开同一张图，就能对比两种方法的定位结果和耗时。下方的七格字符分割仅用于展示，LPRNet 读取的是缩放到 94 × 24 的整张车牌图。

## 开发环境

使用 Windows 10

| 组件 | 当时的版本 |
| --- | --- |
| Python | 3.8.19 |
| OpenCV | 4.1.2 |
| PyTorch | 1.8.1+cu111 |
| torchvision | 0.9.1+cu111 |
| PyTorch 对应的 CUDA 版本 | 11.1 |
| NumPy / Pillow | 1.18.5 / 7.1.2 |
| Matplotlib / pandas | 3.2.2 / 1.1.4 |
| SciPy / requests | 1.4.1 / 2.23.0 |

## 运行


```bash
python -m pip install -r requirements.txt
python main.py
```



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

**CCPD 仅提供官方链接。** YOLOv5 数据集用的是CCPD2019，直接百度就有。

## 代码来源

- [Ultralytics YOLOv5 v6.0](https://github.com/ultralytics/yolov5/tree/v6.0) 提供目标检测代码，保留 [GPL-3.0 许可](third_party/YOLOv5-GPL-3.0.txt)。
- [LPRNet_Pytorch](https://github.com/sirius-ai/LPRNet_Pytorch) 提供字符识别实现，本项目调整了数据读取和推理流程，保留 [Apache-2.0 许可](third_party/LPRNet-Apache-2.0.txt)。

这是 2024 年弄的源码存档，如果有问题可以联系QQ482822012。

## 开源协议

本项目源码采用 [GNU 通用公共许可证第 3 版（GPL-3.0-only）](LICENSE)。第三方组件保留各自的版权声明和许可条款。数据集、示例图片和模型权重不在本项目的源码授权范围内。
