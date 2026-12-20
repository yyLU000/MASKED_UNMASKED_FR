import cv2 as cv
import math
import numpy as np
import os

def calculate_angle(point1, point2):
    delta_y = point2[1] - point1[1]
    delta_x = point2[0] - point1[0]
    angle_rad = math.atan2(delta_y, delta_x)
    angle_deg = math.degrees(angle_rad)
    return angle_deg

def rotate_image(image, angle):
    if (angle<-90):
        angle+=180
    if (angle>90):
        angle=angle-180
    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)

    M = cv.getRotationMatrix2D((cX, cY), angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY

    rotated = cv.warpAffine(image, M, (nW, nH))
    return rotated


# 加载预训练的Haar级联分类器文件
eye_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_eye.xml')
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')
# 读取图像
dataset_path = "../data/georgia_tech/Dataset_1"

X = []
y = []
for subject_name in os.listdir(dataset_path):
    y.append(subject_name)
    subject_images_dir = os.path.join(dataset_path, subject_name)

    temp_x_list = []
    for img_name in os.listdir(subject_images_dir):
        # write code to read each 'img'
        if not img_name[-3:]=='jpg':
            continue
        img_id=int(img_name.split(".")[0])
        img_path=os.path.join(subject_images_dir,img_name)
        # add the img to temp_x_list
        img=cv.imread(img_path)
        temp_x_list.append(img)
    X.append(temp_x_list)

for id, x_list in enumerate(X):
    cnt=1
    for img in x_list:
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # 检测人脸
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            
            # 在人脸区域内检测眼睛
            roi_gray = gray[y:y + h, x:x + w]
            roi_color = img[y:y + h, x:x + w]
            eyes = eye_cascade.detectMultiScale(roi_gray)

        if (len(eyes))<2:
            print("No eyes detected!")
        else:
            x1,y1,w1,h1=eyes[0]
            x2,y2,w2,h2=eyes[1]
            area_1=(x1-(x2+w2))*(y1-(y2+h2))
            area_1=abs(area_1)
            area_2=(x1+w1-x2)*(y1+h1-y2)
            area_2=abs(area_2)
            '''
            if area_1<area_2:
                cv2.rectangle(img, (x2, y2), (x1 + w1, y1 + h1), (0, 255, 0), 2)
            else:
                cv2.rectangle(img, (x1, y1), (x2 + w2, y2 + h2), (0, 255, 0), 2)
            '''

            center_1=(0.5*(x1+x1+w1), 0.5*(y1+y1+h1))
            center_2=(0.5*(x2+x2+w2), 0.5*(y2+y2+h2))

            ang=calculate_angle(center_1,center_2)
            img=rotate_image(img,ang)


            folder_name="s"+"{:02}".format(id+1)
            folder_path = os.path.join('../data/georgia_tech/rotated_dataset', folder_name)
            img_name="{:02}".format(cnt)+'.jpg'
            os.makedirs(folder_path, exist_ok=True)
            # 保存图像到指定文件夹
            output_path = os.path.join(folder_path, img_name)
            cv.imwrite(output_path, img)
            cnt+=1
