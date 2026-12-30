import cv2
import torch
import numpy as np

def yolov5_plate_recognition(img):
    # 加载训练好的 YOLOv5 模型
    model = torch.hub.load('.', 'custom',
                        path='./weights/best.pt',
                        source='local')

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 进行推理
    results = model(img_rgb)

    roi = None
    # 遍历检测到的结果
    for detection in results.xyxy[0]:
        # 获取边界框坐标
        x1, y1, x2, y2, confidence, class_pred = detection.tolist()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # 提取子图像
        roi = img[y1:y2, x1:x2]

        # 显示子图像
        # cv2.imshow('Sub Image', roi)
        # cv2.waitKey(0)

    return roi

    

# test
# if __name__ == '__main__':
#     img = cv2.imread('D:\\code\\opencv_lprnet_lpr\\plate_testdata\\b5.jpg')
#     roi = yolov5_plate_recognition(img)
#     cv2.imshow('Sub Image', roi)
#     cv2.waitKey(0)