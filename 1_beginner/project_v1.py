# import more libraries as you need
import os
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import dlib
import glob
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# T1  start _______________________________________________________________________________
# Read in Dataset
# change the dataset path here according to your folder structure
dataset_path = "../data/georgia_tech/Dataset_1"


y = []
id = []
X = []
for subject_name in os.listdir(dataset_path):
    y.append(subject_name)
    subject_images_dir = os.path.join(dataset_path, subject_name)
    
    label = int(subject_name.split('s')[1]) # the id of face
    id.append(label)

    temp_x_list = []
    for img_name in os.listdir(subject_images_dir):
        # write code to read each 'img'
        if not img_name[-3:] == 'jpg':
            continue
        img_id = int(img_name.split('.')[0])
        img_path = os.path.join(subject_images_dir, img_name)

        # add the img to temp_x_list
        img = cv.imread(img_path)
        temp_x_list.append(img)
    X.append(temp_x_list)


# T1  end ___________________________________________________________________________

# T2,T3  start __________________________________________________________________
X_processed = []
X_masked = []

# write the code to detect face in the image (x) using dlib facedetection library
pretrained_model = '../models/shape_predictor_68_face_landmarks.dat'

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(pretrained_model)

for s_img in X:
    temp_X_processed = []
    temp_X_masked = []
    for idx,img in enumerate(s_img):
        dets = detector(img, 1) # detect face in the image
        
        if len(dets) == 0:  
            continue
        
        # chooses the first face detected
        d = dets[0]
        x1=d.left()
        y1=d.top()
        x2=d.right()
        y2=d.bottom()

        # crop the face region
        # convert to grayscale 
        # resize to 150x150
        img_p = img[y1:y2, x1:x2]
        img_p = cv.cvtColor(img_p, cv.COLOR_BGR2GRAY)
        img_p = cv.resize(img_p, (150, 150))
        temp_X_processed.append(img_p)

        # detect landmarks
        shape = predictor(img,d)

        # add mask to the face
        # use 68 landmarks to create a mask
        mask_points = [shape.part(i) for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,35,28,31]]
        mask_points = np.array([[point.x, point.y] for point in mask_points], np.int32)
        print(mask_points)
        mask_color = (255,255,255)
        cv.fillPoly(img, [mask_points], mask_color)
        
        
        # crop the face region
        # convert to grayscale 
        # resize to 150x150
        img_m = img[y1:y2, x1:x2]
        img_m = cv.cvtColor(img_m, cv.COLOR_BGR2GRAY)
        img_m = cv.resize(img_m, (150, 150))
        temp_X_masked.append(img_m)
        plt.imshow(img, cmap = 'gray')
        plt.show()

    X_processed.append(temp_X_processed)
    X_masked.append(temp_X_masked)
    break
# T2,T3  end ____________________________________________________________________________


# T4  start _____________________________________________________________________________

X_mask_features = []
X_processed_features = []

for x_list in X_masked:
    temp_X_mask_features = []
    for x in x_list:
        # use HOG to extract features from each masked image
        x_feature = hog(x, orientations=8, pixels_per_cell=(10, 10),
                        cells_per_block=(1, 1), visualize=False, multichannel=False)
        temp_X_mask_features.append(x_feature)
    X_mask_features.append(temp_X_mask_features)

for x_list in X_processed:
    temp_X_proc_features = []
    for x in x_list:
        # use HOG to extract features from each masked image
        x_feature = hog(x, orientations=8, pixels_per_cell=(10, 10),
                        cells_per_block=(1, 1), visualize=False, multichannel=False)
        temp_X_proc_features.append(x_feature)
    X_processed_features.append(temp_X_proc_features)

#print(len(X_features[0]))

X_combined = []  # 750*2 = 1500

# 展平，去除子目录
flattened_X_processed_f = [i for sub in X_processed_features for i in sub]  # 50*15 =750
flattened_X_masked_f = [i for sub in X_mask_features for i in sub]


# 将不带口罩的图像添加到合并列表中，is_masked 为 False
for img in flattened_X_processed_f:
    X_combined.append((img, False))

# 将带口罩的图像添加到合并列表中，is_masked 为 True
for img in flattened_X_masked_f:
    X_combined.append((img, True))


X_comb = [img for img, _ in X_combined]
y_labels = [1 if is_masked else 0 for _, is_masked in X_combined]

print(len(X_comb))
print(len(y_labels))

# split test and train data
X_mask_detector_train, X_mask_detector_test, y_mask_detector_train, y_mask_detector_test = train_test_split(X_comb, y_labels, test_size=0.20, random_state=42)
#random_state=42 is used to ensure reproducibility.

#print(X_mask_detector_train)

X_train = np.array(X_mask_detector_train)
y_train = np.array(y_mask_detector_train)

X_test = np.array(X_mask_detector_test)
y_test = np.array(y_mask_detector_test)

print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

clf = SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# T4  end _____________________________________________________________________________
