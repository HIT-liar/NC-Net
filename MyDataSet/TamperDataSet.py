import json
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

class TamperDetectionDataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
    pixel_std = torch.Tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)

    def __init__(
        self,
        base_image_dir,
        image_size: int = 512,
        json_dir: str = "mydata_train",
    ):
        self.base_image_dir = base_image_dir
        self.image_size = image_size
        self.dataset = []

         # 遍历 json_dir 目录中的所有 JSON 文件
        for json_file in os.listdir(json_dir):
            if json_file.endswith(".json"):
                json_path = os.path.join(json_dir, json_file)
                with open(json_path) as f:
                    self.dataset.extend(json.load(f))  # 将每个 JSON 文件的内容合并到 dataset 中

        print(f"Loaded {len(self.dataset)} tamper detection samples")

    def __len__(self):
        return len(self.dataset)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize pixel values and pad to a square input."""
        x = x / 255
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.image_size - h
        padw = self.image_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        label = sample["label"]
        # 创建一个长度为 13 的全零 Tensor
        label_tensor = torch.zeros(13)
        # 将 label 中对应位置的值置为 1
        label_tensor[label] = 1
        
        # 加载图像
        image_path = os.path.join(self.base_image_dir, sample["image"])
        image_path = image_path.replace('/mnt/pfs-gv8sxa/tts/dhg/lz/LISA/dataset','/data3/zhs/dataset')
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ori_size = image.shape[:2]
        
        # 处理图像
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        
        # 加载分割掩码
        if 0 in label:
            mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        elif 2 in label:
            mask = torch.ones((1, self.image_size, self.image_size), dtype=torch.float32)
        else:
            mask_path = os.path.join(self.base_image_dir, sample["mask"])
            mask_path = mask_path.replace('/mnt/pfs-gv8sxa/tts/dhg/lz/LISA/dataset','/data3/zhs/dataset')
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask > 100).astype(np.float32)  # 二值化处理
            mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            mask = torch.from_numpy(mask).unsqueeze(0)  # 增加通道维度
        
        # 图像预处理
        image_tensor = self.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())


        return (
            image_tensor,
            mask,      # 分割掩码
            label_tensor,
            ori_size,
        )