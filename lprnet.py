import cv2
import numpy as np
import torch
from PIL import Image
from models.LPRNet import build_lprnet


def lprnet(lprnet_img=None):

    CHARS = ['京', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑',
            '苏', '浙', '皖', '闽', '赣', '鲁', '豫', '鄂', '湘', '粤',
            '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁',
            '新',
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
            'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
            'W', 'X', 'Y', 'Z', 'I', 'O', '-'
            ]
    CHARS_DICT = {char: i for i, char in enumerate(CHARS)}


    pretrained_model_path = './weights/LPRNet__iteration_24500_2.pth'

    # 构建并加载模型
    lprnet = build_lprnet(lpr_max_len=8, phase=False, class_num=len(CHARS), dropout_rate=0)
    lprnet.load_state_dict(torch.load(pretrained_model_path, map_location=torch.device('cpu')))
    lprnet.eval()

    # 测试读取测试图像
    # test_image_path = './plate_testdata/test/川JK0707.jpg'
    # img = Image.open(test_image_path).convert('RGB')
    # img = cv2.cvtColor(lprnet_img, cv2.BGR2RGB)
    # img = np.array(img).transpose(2, 0, 1)  # 转换图像格式

    img = np.array(lprnet_img).transpose(2, 0, 1)  # 转换图像格式
    img = img / 255.0  # 归一化

    # 转换为PyTorch张量
    img_tensor = torch.from_numpy(img).float().unsqueeze(0)

    # 预测
    with torch.no_grad():
        outputs = lprnet(img_tensor)

    # 获取预测结果
    preb_labels = []
    for i in range(outputs.shape[0]):
        preb = outputs[i, :, :]
        preb_label = []
        for j in range(preb.shape[1]):
            preb_label.append(np.argmax(preb[:, j], axis=0))
        no_repeat_blank_label = []
        pre_c = preb_label[0]
        if pre_c != len(CHARS) - 1:
            no_repeat_blank_label.append(pre_c)
        for c in preb_label:
            if (pre_c == c) or (c == len(CHARS) - 1):
                if c == len(CHARS) - 1:
                    pre_c = c
                continue
            no_repeat_blank_label.append(c)
            pre_c = c
        preb_labels.append(no_repeat_blank_label)

    # 显示预测结果
    predicted = ''.join([CHARS[char] for char in preb_labels[0]])
    # print(f"车牌为: {predicted}")

    return predicted

# 测试
# img_path = './plate_testdata/test/川JK0707.jpg'
# img = cv2.imread(img_path)
# img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# lprnet()
