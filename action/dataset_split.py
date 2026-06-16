import os
import random
import shutil
import torch
import torchvision.transforms as transforms

class MotionDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = [f for f in os.listdir(os.path.join(root_dir, 'images')) if f.endswith('.jpg')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, 'images', self.images[idx])
        lbl_path = os.path.join(self.root_dir, 'labels', self.images[idx].replace('.jpg', '.txt'))
        image = cv2.imread(img_path)
        with open(lbl_path, 'r') as f:
            label = f.read()
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if self.transform:
            image = self.transform(image)
        return image, label

# 分割脚本
def split_dataset(dataset_dir, train_ratio=0.7, val_ratio=0.2):
    images_dir = os.path.join(dataset_dir, 'images')
    labels_dir = os.path.join(dataset_dir, 'labels')
    images = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    random.shuffle(images)
    n_train = int(len(images) * train_ratio)
    n_val = int(len(images) * val_ratio)
    for d in ['train', 'val', 'test']:
        os.makedirs(os.path.join(dataset_dir, 'images', d), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, 'labels', d), exist_ok=True)
    for i, img in enumerate(images):
        img_path = os.path.join(images_dir, img)
        lbl_path = os.path.join(labels_dir, img.replace('.jpg', '.txt'))
        if i < n_train:
            d = 'train'
        elif i < n_train + n_val:
            d = 'val'
        else:
            d = 'test'
        shutil.move(img_path, os.path.join(dataset_dir, 'images', d, img))
        if os.path.exists(lbl_path):
            shutil.move(lbl_path, os.path.join(dataset_dir, 'labels', d, img.replace('.jpg', '.txt')))

if __name__ == "__main__":
    os.makedirs('motion_dataset/images', exist_ok=True)
    os.makedirs('motion_dataset/labels', exist_ok=True)
    # 放图片到 motion_dataset/images, 标签到 labels
    split_dataset('motion_dataset')
    # 测试 DataLoader
    transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.Normalize([0.5], [0.5])])
    dataset = MotionDataset('motion_dataset/train', transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
    for images, labels in loader:
        print("Batch shape:", images.shape)
        break