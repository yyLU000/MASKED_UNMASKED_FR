# try using ResNet
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from PIL import Image
import numpy as np
import cv2 as cv
import dlib

class FaceDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

BATCH_SIZE = 16
NUM_CLASSES = 50
EPOCHS = 10
LEARNING_RATE = 0.001

# Read in Dataset
# change the dataset path here according to your folder structure
dataset_path = "../data/georgia_tech/Dataset_1"

X = []
y = []
id = []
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

y = np.array([[i]*15 for i in range(NUM_CLASSES)]).flatten()

pretrained_model = '../models/shape_predictor_68_face_landmarks.dat'
detector = dlib.get_frontal_face_detector()

# face detector -- forming X_
X_ = []
for s_img in X:
    temp_X_processed = []
    for idx, img in enumerate(s_img):
        dets = detector(img, 1) # detect face in the image
        
        if len(dets) == 0:  
            continue
        
        # chooses the first face detected
        d = dets[0]
        x1 = d.left()
        y1 = d.top()
        x2 = d.right()
        y2 = d.bottom()

        # crop the face region
        # convert to grayscale 
        img_p = img[ y1 : y2, x1 : x2 ]
        img_p = cv.cvtColor(img_p, cv.COLOR_BGR2RGB)
        img_p = cv.resize(img_p, (224, 224))
        temp_X_processed.append(img_p)

    X_.append(temp_X_processed)

X_flattened = [i for sub in X_ for i in sub]  # 50*15 = 750

data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

X_train, X_test, y_train, y_test = train_test_split(X_flattened, y, test_size=0.2, stratify=y, random_state=42)
train_dataset = FaceDataset(X_train, y_train, transform=data_transforms)
test_dataset = FaceDataset(X_test, y_test, transform=data_transforms)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# 加载预训练的 ResNet 模型
model = models.resnet50(pretrained=True)

# 修改最后的全连接层
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

# 使用 GPU 训练（如果可用）
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 训练和验证模型
def train_model(model, criterion, optimizer, num_epochs=EPOCHS):
    best_model_wts = model.state_dict()
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = test_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.double() / len(dataloader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'test' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict()

    print(f'Best test Acc: {best_acc:.4f}')

    model.load_state_dict(best_model_wts)
    return model

# 训练模型
model = train_model(model, criterion, optimizer, num_epochs=EPOCHS)