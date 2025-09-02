import json
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from io import BytesIO

class TamperDetectionDatasetD(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
    pixel_std = torch.Tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)

    def __init__(
        self,
        base_image_dir,
        image_size: int = 512,
        json_dir: str = "mydata_train",
        perturbation_type: str = None,  # ['gaussian_noise', 'gaussian_blur', 'jpeg']
        perturbation_params: dict = None
    ):
        self.base_image_dir = base_image_dir
        self.image_size = image_size
        self.perturbation_type = perturbation_type
        self.perturbation_params = perturbation_params or {}
        self.dataset = []

        # 遍历 json_dir 目录中的所有 JSON 文件
        for json_file in os.listdir(json_dir):
            if json_file.endswith(".json"):
                json_path = os.path.join(json_dir, json_file)
                with open(json_path) as f:
                    self.dataset.extend(json.load(f))

        print(f"Loaded {len(self.dataset)} tamper detection samples")

    def __len__(self):
        return len(self.dataset)

    def _apply_perturbation(self, image):
        """应用指定的扰动到图像上"""
        if self.perturbation_type == 'gaussian_noise':
            return self._add_gaussian_noise(image)
        elif self.perturbation_type == 'gaussian_blur':
            return self._apply_gaussian_blur(image)
        elif self.perturbation_type == 'jpeg':
            return self._apply_jpeg_compression(image)
        return image

    def _add_gaussian_noise(self, image):
        """添加高斯噪声"""
        std = self.perturbation_params.get('std', 0)
        image = image.astype(np.float32)
        noise = np.random.normal(0, std, image.shape)
        noisy_image = image + noise
        return np.clip(noisy_image, 0, 255).astype(np.uint8)

    def _apply_gaussian_blur(self, image):
        """应用高斯模糊"""
        ksize = self.perturbation_params.get('kernel_size', 5)
        sigma = self.perturbation_params.get('sigma', 1)
        # 确保内核大小为奇数
        ksize = ksize + 1 if ksize % 2 == 0 else ksize
        return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma)

    def _apply_jpeg_compression(self, image):
        """应用JPEG压缩"""
        quality = self.perturbation_params.get('quality', 75)
        # 使用OpenCV进行JPEG压缩
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encimg = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), encode_param)
        decoded = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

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
        label_tensor = torch.zeros(13)
        label_tensor[label] = 1
        
        # 加载图像
        image_path = os.path.join(self.base_image_dir, sample["image"])
        image_path = image_path.replace('/mnt/pfs-gv8sxa/tts/dhg/lz/LISA/dataset','/data3/zhs/dataset')
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ori_size = image.shape[:2]
        
        # 处理图像
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        
        # 应用扰动（仅当指定类型时）
        if self.perturbation_type:
            image = self._apply_perturbation(image)
        
        # 加载分割掩码
        if 0 in label:
            mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        elif 2 in label:
            mask = torch.ones((1, self.image_size, self.image_size), dtype=torch.float32)
        else:
            mask_path = os.path.join(self.base_image_dir, sample["mask"])
            mask_path = mask_path.replace('/mnt/pfs-gv8sxa/tts/dhg/lz/LISA/dataset','/data3/zhs/dataset')
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask > 100).astype(np.float32)
            mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            mask = torch.from_numpy(mask).unsqueeze(0)
        
        # 图像预处理
        image_tensor = self.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())

        return (
            image_tensor,
            mask,
            label_tensor,
            ori_size,
        )


# 使用实例
if __name__ == "__main__":
    # 测试高斯噪声（标准差=15）
    noise_dataset = TamperDetectionDatasetD(
        base_image_dir="path/to/images",
        perturbation_type='gaussian_noise',
        perturbation_params={'std': 15}
    )

    # 测试高斯模糊（内核大小=7，sigma=2）
    blur_dataset = TamperDetectionDatasetD(
        base_image_dir="path/to/images",
        perturbation_type='gaussian_blur',
        perturbation_params={'kernel_size': 7, 'sigma': 2}
    )

    # 测试JPEG压缩（质量因子=50）
    jpeg_dataset = TamperDetectionDatasetD(
        base_image_dir="path/to/images",
        perturbation_type='jpeg',
        perturbation_params={'quality': 50}
    )

    # 原始无扰动数据
    clean_dataset = TamperDetectionDatasetD(base_image_dir="path/to/images")