import random
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import cv2
import os
import torch.nn.functional as F

from model.TamperDetector_gatecls import TamperDetector


os.environ["CUDA_VISIBLE_DEVICES"] = "6"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    """设置随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def preprocess(x: torch.Tensor) -> torch.Tensor:
    pixel_mean = torch.Tensor([0.485, 0.456, 0.406]).view(-1, 1, 1).to(x.device)  # 适配设备
    pixel_std = torch.Tensor([0.229, 0.224, 0.225]).view(-1, 1, 1).to(x.device)
    """Normalize pixel values and pad to a square input."""
    x = x / 255.0
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    padh = 512 - h
    padw = 512 - w
    x = F.pad(x, (0, padw, 0, padh))  # 右、左、下、上填充
    return x

def save_binary_mask(mask_tensor, save_path, ori_size=None):
    """
    保存二值掩码为图片
    Args:
        mask_tensor: PyTorch张量 (shape: [H, W] 或 [1, H, W] 或 [H, W, 1])
        save_path: 保存路径（如 "./pred_mask.png"）
        ori_size: 原始图像尺寸 (H, W)，可选，用于调整掩码尺寸
    """
    # 1. 处理张量维度（确保为 [H, W]）
    if mask_tensor.dim() == 3:
        mask_tensor = mask_tensor.squeeze(0)  # 移除通道维度（如 [1, H, W] → [H, W]）
    
    # 2. 转换为numpy数组并调整数据类型（0→0，1→255，符合图片灰度值范围）
    mask_np = mask_tensor.cpu().detach().numpy()  # 从GPU转到CPU并脱离计算图
    mask_np = (mask_np * 255).astype(np.uint8)  # 二值掩码（0/1）→ 灰度值（0/255）
    
    # 3. 可选：调整掩码尺寸为原始图像尺寸（若插值后尺寸不匹配）
    if ori_size is not None and mask_np.shape != ori_size:
        mask_np = cv2.resize(mask_np, (ori_size[1], ori_size[0]), interpolation=cv2.INTER_NEAREST)
    
    # 4. 创建保存目录（避免路径不存在报错）
    save_dir = os.path.dirname(save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    
    # 5. 保存图片（单通道灰度图）
    cv2.imwrite(save_path, mask_np)
    print(f"二值掩码已保存至：{save_path}")


if __name__ == "__main__":
    set_seed(42)
    model = TamperDetector().to(device)
    model.eval()  # 推理模式（禁用Dropout等），重要！

    perturbation_type = 'gaussian_blur'
    perturbation_params = {'sigma': 5, }

    # 读取并预处理图像
    image_path = "/data/zhs2/NC-Net/imgs/0.jpg"
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"未找到图像文件：{image_path}")
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR→RGB
    ori_size = image_rgb.shape[:2]  # 原始图像尺寸 (H, W)
        
    # 图像缩放与张量转换
    image_resized = cv2.resize(image_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).contiguous()  # (H,W,C)→(C,H,W)
    image_tensor = preprocess(image_tensor).unsqueeze(0).to(device)  # 加batch维度并送GPU

    # 加载模型权重
    checkpoint_path = "/data/zhs2/NC-Net/weight/checkpoint.pth"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"未找到模型权重：{checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])

    # 模型推理（禁用梯度计算，节省内存）
    with torch.no_grad():
        rmask = torch.randn(1, 1, 512, 512).to(device)
        pred_dict = model(image_tensor, rmask)
        pred_mask = pred_dict['pred_mask']  # 模型输出的掩码
        
        # 调整掩码尺寸为原始图像尺寸
        pred_mask = F.interpolate(
            pred_mask, 
            size=ori_size,  # 直接用原始尺寸 (H,W)，无需单独取0
            mode='bilinear', 
            align_corners=False
        ).squeeze()  # 移除batch和通道维度 → (H,W)
        
        # 二值化（阈值0.5）
        pred_bin = (pred_mask > 0.5).float()  # 0.0（背景）或1.0（篡改区域）

    # 保存二值掩码
    save_path = "/data/zhs2/NC-Net/test_output/pred_mask_0.png"  # 自定义保存路径
    save_binary_mask(pred_bin, save_path, ori_size)

    