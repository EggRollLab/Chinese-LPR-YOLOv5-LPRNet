import cv2
import numpy as np


def plate_location(img):

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    GaussianBlur_img = cv2.GaussianBlur(gray_img, (3, 3), 0)

    medianBlur_img = cv2.medianBlur(GaussianBlur_img, 5)

    Sobel_img = cv2.Sobel(medianBlur_img, cv2.CV_8U, 1, 0, ksize=3)
    # canny = cv2.Canny(medianBlur_img, 150, 255)

    ret, binary_img = cv2.threshold(Sobel_img, 175, 255, cv2.THRESH_BINARY)  # 二值化


    # 形态学卷积核
    # kernel = np.ones((5, 5), np.uint8)
    # close_img = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel)  # 闭运算
    # open_img = cv2.morphologyEx(close_img, cv2.MORPH_OPEN, kernel)  # 开运算

    kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

	# 膨胀
    dilate_img1 = cv2.dilate(binary_img, kernel2, iterations=1)
	# 腐蚀
    erode_img = cv2.erode(dilate_img1, kernel1, iterations=1)
	# 膨胀
    dilate_img2 = cv2.dilate(erode_img, kernel2, iterations=3)
    # dilation_img = cv2.dilate(open_img, np.ones([5, 5], np.uint8), iterations=3)
    
    # 轮廓查找
    # contours, hierarchy = cv2.findContours(dilate_img2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours, hierarchy = cv2.findContours(dilate_img2, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # cv2.imshow('erzhihua', dilate_img2)
    # cv2.waitKey()

    # 获得车牌轮廓
    rectangle = []
    for c in contours:
        x, y = [], []
        for point in c:
            y.append(point[0][0])
            x.append(point[0][1])
        r = [min(y), min(x), max(y), max(x)]
        rectangle.append(r)


    # 根据颜色阈值来定位车牌所在区域
    dist_r = []
    max_mean = 0

    for r in rectangle:
    # for r in rectangle:
        block = img[r[1]:r[3], r[0]:r[2]]
        hsv = cv2.cvtColor(block, cv2.COLOR_BGR2HSV)

        # 蓝色
        lower = np.array([100, 50, 50])
        upper = np.array([140, 255, 255])


        result = cv2.inRange(hsv, lower, upper)
        
        # 用计算均值的方式找颜色最多的区块
        mean = np.mean(result)
        if mean > max_mean:
            max_mean = mean
            dist_r = r

    cv2.rectangle(img, (dist_r[0] + 3, dist_r[1]), (dist_r[2] - 3, dist_r[3]), (0, 255, 0), 2)

    # 获取子矩阵
    roi = img[dist_r[1]:dist_r[3], dist_r[0]:dist_r[2]]
    # cv2.imshow("lpr", img)
    # cv2.waitKey(0)
    # print(roi)
    return roi



# 图像分割----------------------------------------------------------------
def Str_Segmentation(roi):
    # cv2.imshow('1231321321', roi)
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    ret, gray_roi = cv2.threshold(gray_roi, 140, 255, cv2.THRESH_BINARY) # 二值化处理


    kernel_m = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilate_roi = cv2.dilate(gray_roi, kernel_m, iterations=1)
    erode_roi = cv2.erode(dilate_roi, kernel_m, iterations=1)
    
    # 对二值化后的图像进行投影
    horizontal_projection = np.sum(gray_roi, axis=1)

    # 设置投影阈值
    projection_threshold = 0.2 * np.max(horizontal_projection)

    # 获取投影上方和下方的边界
    upper_bound = np.argmax(horizontal_projection > projection_threshold)
    lower_bound = len(horizontal_projection) - np.argmax(horizontal_projection[::-1] > projection_threshold)

    # 截取车牌区域
    plate_roi = gray_roi[upper_bound:lower_bound, :]

    # 进行字符分割
    char_images = []
    char_width = plate_roi.shape[1] // 7


    for i in range(7):
        start_col = i * char_width
        end_col = (i + 1) * char_width
        char_img = plate_roi[:, start_col:end_col]

        # 调整字符图像像素
        char_img_resized = cv2.resize(char_img, (20, 30))

        char_images.append(char_img_resized)

    # 显示分割后的字符图像
    # for i, char_img in enumerate(char_images):
        # filename = f'char_{i + 1}.png'
        # cv2.imwrite(filename, char_img, params=None)
        # cv2.imshow(f'Char {i+1}', char_img)
        # print(i)
        
    # cv2.imshow("sadsad1s", gray_roi)  
    # cv2.waitKey(0)
    
    return char_images

# 测试
# if __name__ == '__main__':
#     # 传入分割好的单字符车牌图片
#     img = cv2.imread('./testdata/b1.jpg')
#     roi = plate_location(img)   # 定位
#     Str_Segmentation(roi)


    # cv2.imwrite('temp_roi.jpg', roi) 
    # cv2.imshow('1231321321', roi)
#     cv2.waitKey()
#     cv2.desroyAllWindows()
#     images = Str_Segmentation(roi) # 分割



