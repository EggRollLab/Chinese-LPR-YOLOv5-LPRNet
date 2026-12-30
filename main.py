import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image, ImageTk
from plate_opencv import *
from lprnet import *
from plate_yolov5s import *

import time

roi_img = None # 车牌子矩阵图片
segmentation_img = None # 分割后图片
prediction_label = None # 预测结果
roi_text = None # 检测文本



def select_image():
    global roi_img, segmentation_img, prediction_label, canvas, text_id, roi_text
    file_path = filedialog.askopenfilename(filetypes=[("imgfiles", "*.png;*.jpg;*.jpeg;*.gif")])
    
    start_time = time.time() # 计算用时

    if file_path:
        image = cv2.imread(file_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 将图像转换为PIL格式，并调整大小到580x430
        pil_image = Image.fromarray(image).resize((580, 430), Image.ANTIALIAS)
        tk_image = ImageTk.PhotoImage(pil_image)

        # 在canvas上显示选择的图片
        canvas.create_image(290, 215, image=tk_image, anchor='center')
        canvas.image = tk_image  # 保存引用，防止垃圾回收
        canvas.delete(text_id)  # 删除提示文字

        # 获取并显示ROI
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 模式选择
        current_mode = mode.get()
        if current_mode == "模式1":
            print("当前选中的是模式1")
            status_label.config(text="正在识别中...")
            root.update()  # 更新界面，确保标签能及时显示
            roi = plate_location(image)  # 使用原图 'image' 调用车牌定位
            update_roi_label(roi)  # 调用函数以显示调整大小后的ROI图像
            # 隐藏标签
            status_label.config(text="")

        elif current_mode == "模式2":
            print("当前选中的是模式2")
            status_label.config(text="正在识别中...")
            root.update()  # 更新界面，确保标签能及时显示
            roi = yolov5_plate_recognition(image)  # 使用YOLOv5模型进行车牌识别
            if roi is None:
                print("未检测到车牌")
                # 隐藏标签
                status_label.config(text="")
                roi_text = tk.Label(text="未检测到车牌", font=("Arial", 14))
                roi_text.place(x=250, y=460)

            else:
                remove_roi_text()
                print("检测到车牌")    
                update_roi_label(roi)
                # 隐藏标签
                status_label.config(text="")

            


    # 字符分割
    segmented_imgs = Str_Segmentation(roi)
    update_segmented_label(segmented_imgs)


    # 字符识别
    lprnet_img = cv2.resize(roi, (94, 24))
    predicted = lprnet(lprnet_img)
    # predicted = '车牌号：' + predicted
    # if如果预测结果标签已存在就更新内容else创建新标签
    if prediction_label is not None:
        prediction_label.config(text=predicted, font=("Helvetica", 16), fg = "#0000FF")
    else:
        prediction_label = tk.Label(root, text=predicted, font=("Helvetica", 16), fg = "#0000FF")
        # prediction_label.pack()
        prediction_label.place(x=125, y=565)
    # prediction_label = tk.Label(root, text=predicted)
    # prediction_label.pack()

    # 计算用时
    elapsed_time = time.time() - start_time
    print(f"识别用时: {elapsed_time:.3f}秒")
    time_label.config(text=f"识别用时: {elapsed_time:.3f}秒")  # 更新标签显示用时
    time_label.place(x=400, y=550)
    
    if roi is None:
        time_label.config(text="识别用时: 0.000秒")
        return

def update_roi_label(roi):
    global roi_img


    resized_roi = cv2.resize(roi, (200, 60))
    resized_roi = cv2.cvtColor(resized_roi, cv2.COLOR_BGR2RGB)
    
    # 将调整后的ROI转为PIL格式
    pil_roi = Image.fromarray(resized_roi)

    # 转为Tkinter支持的格式
    tk_roi = ImageTk.PhotoImage(pil_roi)

    # 如果ROI标签已存在就更新内容，否则创建新标签
    if roi_img is not None:
        roi_img.config(image=tk_roi)
        roi_img.image = tk_roi
    else:
        # 创建标签，用于显示调整后的ROI
        roi_img = tk.Label(root, image=tk_roi)
        roi_img.image = tk_roi  # 保存引用
        # roi_img.pack(side=tk.LEFT)
        roi_img.place(x=30, y=450)


def update_segmented_label(segmented_imgs):
    # 显示分割后的图像
    seg_frame = tk.Frame(root)  # 创建一个新的框架用于水平放置标签
    # seg_frame.pack()
    seg_frame.place(x=30, y=520)

        # 显示分割后的图像
    if hasattr(select_image, 'seg_img_labels'):
        # 如果已经存在分割图像标签，则更新
        for i, img in enumerate(segmented_imgs):
            pil_seg_img = Image.fromarray(img)
            tk_seg_img = ImageTk.PhotoImage(pil_seg_img)
            select_image.seg_img_labels[i].config(image=tk_seg_img)
            select_image.seg_img_labels[i].image = tk_seg_img
    else:
        # 如果还不存在分割图像标签，则创建并展示
        select_image.seg_img_labels = []  # 用于存储分割图像标签
        for img in segmented_imgs:
            pil_seg_img = Image.fromarray(img)
            tk_seg_img = ImageTk.PhotoImage(pil_seg_img)

            seg_img_label = tk.Label(seg_frame)
            seg_img_label.config(image=tk_seg_img)
            seg_img_label.image = tk_seg_img
            seg_img_label.pack(side=tk.LEFT)
            # seg_img_label.place(x=30, y=510)
            select_image.seg_img_labels.append(seg_img_label)


def update_lprnet_label(roi, lprnet, prediction_label, root):
    # 字符识别
    lprnet_img = cv2.resize(roi, (94, 24))
    predicted = lprnet(lprnet_img)
    
    # if预测结果标签已存在就更新内容else创建新标签
    if prediction_label is not None:
        prediction_label.config(text=predicted, font=("Helvetica", 16))  # 使用更大的字体
    else:
        prediction_label = tk.Label(root, text=predicted, font=("Helvetica", 16))
        prediction_label.place(x=125, y=565)


    

def create_roi():
    # 创建一个标签用于占位
    placeholder_label = tk.Label(root, text="车牌定位", font=("Arial", 30), bd=1, relief="solid")
    placeholder_label.place(x=30, y=450)

def create_segmented():
    # 创建一个标签用于占位
    placeholder_label = tk.Label(root, text="字符分割", font=("Arial", 18), bd=1, relief="solid")
    placeholder_label.place(x=30, y=520)

def create_prediction():
    # 创建一个标签用于占位
    placeholder_label = tk.Label(root, text="车牌号：", font=("Arial", 20))
    placeholder_label.place(x=30, y=560)
    
def select_mode():
    print("当前选中的模式是:", mode.get())



def remove_roi_text():
    if roi_text is not None:
        roi_text.destroy()  # 销毁文本标签






if __name__ == '__main__':
    root = tk.Tk()
    root.title("车牌识别系统")
    root.geometry("600x620")

    create_roi()    # 创建车牌定位占位符
    create_segmented()    # 创建字符分割占位符
    create_prediction()    # 创建预测结果占位符


    # 创建一个StringVar对象用于共享状态
    mode = tk.StringVar()

    # 设置初始状态为模式1
    mode.set("模式1")

    # 创建按钮1：模式1
    button_mode_1 = tk.Radiobutton(root, text="快速识别", variable=mode, value="模式1", command=select_mode)
    button_mode_1.place(x=380, y=510)

    # 创建按钮2：模式2
    button_mode_2 = tk.Radiobutton(root, text="精准识别", variable=mode, value="模式2", command=select_mode)
    button_mode_2.place(x=460, y=510)

    # 创建标签用于显示识别状态
    status_label = tk.Label(root, text="", font=("Helvetica", 12))
    status_label.place(x=260, y=460)


    # 创建一个Canvas用于显示背景和文本
    canvas = tk.Canvas(root, width=580, height=430, bg='lightgrey')
    canvas.pack()

    # 在Canvas上显示提示文字
    text_id = canvas.create_text(290, 215, text="请选择图片", fill="black", font=("Helvetica", 24))


    # 按钮
    button = tk.Button(root, text="选择图片",width=12, height=2, command=select_image)
    button.place(x=410, y=460)
    # button.pack()

    time_label = tk.Label(root, text="识别用时: 0.000秒", font=("Helvetica", 12))
    time_label.place(x=400, y=550)


    root.mainloop()