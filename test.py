import random
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
import os

from MyDataSet.TamperDataSet import TamperDetectionDataset
from MyDataSet.TamperDataSetD import TamperDetectionDatasetD
from model.TamperDetector_gatecls import TamperDetector


os.environ["CUDA_VISIBLE_DEVICES"] = "6"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def evaluate(model, dataloader):
    model.eval()
    metrics = {
        'f1': 0,
        'auc': 0,
        'acc': 0,
        'iou': 0
    }
    
    # 使用 tqdm 显示进度条
    with torch.no_grad():
        with tqdm(dataloader, desc="Validation", unit="batch") as pbar:
            for batch in pbar:
                img_tensor, true_mask, _, ori_size = batch
                img_tensor = img_tensor.to(device)
                true_mask = true_mask.to(device)
                
                # 生成预测mask
                pred_dict = model(img_tensor, true_mask)
                pred_mask = pred_dict['pred_mask']
                
                # 还原原始尺寸
                pred_mask = F.interpolate(pred_mask, size=ori_size[0], 
                                        mode='bilinear', align_corners=False).squeeze()
                true_mask = F.interpolate(true_mask.float(), size=ori_size[0],
                                        mode='nearest').squeeze()
                
                y_true = true_mask.flatten()  # 展平为一维数组
                y_pred = pred_mask.flatten()  

                y_true = y_true.cpu().numpy()  
                y_pred = y_pred.cpu().numpy() 
                
                # 二值化
                pred_bin = (pred_mask > 0.5).float()
                true_bin = (true_mask > 0.5).float()
                
                # 计算指标
                batch_metrics = calculate_metrics(pred_bin, true_bin, y_true, y_pred)
                for k in metrics:
                    metrics[k] += batch_metrics[k]
                
                # 更新进度条描述
                pbar.set_postfix({
                    'F1': f"{batch_metrics['f1']:.4f}",
                    'AUC': f"{batch_metrics['auc']:.4f}",
                    'Acc': f"{batch_metrics['acc']:.4f}",
                    'IoU': f"{batch_metrics['iou']:.4f}"
                })
    
    # 平均指标
    for k in metrics:
        metrics[k] /= len(dataloader)
    return metrics

def calculate_metrics(pred, target, true_for_auc, pred_for_auc):
    auc = roc_auc_score(true_for_auc, pred_for_auc)

    eps = 1e-6
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    tn = ((1 - pred) * (1 - target)).sum()
    
    # F1 Score
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * (precision * recall) / (precision + recall + eps)
    
    # Accuracy
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    
    # IoU (IoU)
    intersection = tp
    union = tp + fp + fn
    iou = intersection / (union + eps)
    
    return {
        'f1': f1.item(),
        'auc': auc.item(),
        'acc': acc.item(),
        'iou': iou.item()
    }

def set_seed(seed):
    """设置随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    set_seed(42)
    model = TamperDetector().to(device)

    perturbation_type='gaussian_blur'
    perturbation_params={'sigma': 5, }


    # 数据加载
    val_dataset = TamperDetectionDataset(base_image_dir="/data3/zhs/dataset", image_size=512 ,json_dir="/data/zhs2/NosieExtractor-main/test_coverage")
    # val_dataset = TamperDetectionDatasetD(base_image_dir="/data3/zhs/dataset", image_size=512 ,json_dir="/data/zhs2/NosieExtractor-main/casiav1", perturbation_type=perturbation_type, perturbation_params=perturbation_params)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    checkpoint = torch.load("your ckpt here")
    model.load_state_dict(checkpoint['model'])
    val_metrics = evaluate(model, val_loader)
    # print(f"test_casiav1: perturbation_type={perturbation_type}, perturbation_params={perturbation_params}")
    print("test_coverage")
    print(f"  Val F1: {val_metrics['f1']:.4f} | Acc: {val_metrics['acc']:.4f}")
    print(f"  IoU: {val_metrics['iou']:.4f} | Auc: {val_metrics['auc']:.4f}")
    exit()
    #----------------------
    # best_f1 = 0
    # best_epoch = 0
    # results = []

    # for epoch in tqdm(range(0, 100)):  
    #     try:
    #         # 加载checkpoint
    #         checkpoint = torch.load(f"/data/zhs2/NosieExtractor-main/output_dir_wocon_newdata2/checkpoint-{epoch}.pth")
    #         model.load_state_dict(checkpoint['model'])
        
    #         # 评估
    #         val_metrics = evaluate(model, val_loader)
        
    #         # 记录结果
    #         results.append({
    #         'epoch': epoch,
    #         'f1': val_metrics['f1'],
    #         'acc': val_metrics['acc'],
    #         'iou': val_metrics['iou'],
    #         'auc': val_metrics['auc']
    #     })
        
    #         # 更新最佳结果
    #         if val_metrics['f1'] > best_f1:
    #             best_f1 = val_metrics['f1']
    #             best_epoch = epoch
            
    #     # 打印当前结果
    #         print(f"\nEpoch {epoch}:")
    #         print(f"  Val F1: {val_metrics['f1']:.4f} | Acc: {val_metrics['acc']:.4f}")
    #         print(f"  IoU: {val_metrics['iou']:.4f} | Auc: {val_metrics['auc']:.4f}")
        
    #     except Exception as e:
    #         print(f"\nError loading checkpoint-{epoch}.pth: {str(e)}")
    #         continue

    # # 输出最终结果
    # print("\n=== Best Result ===")
    # print(f"Best Epoch: {best_epoch}")
    # print(f"Best F1: {best_f1:.4f}")
    # exit()