import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from Extractor.NoiseExtractor_gate import NoiseExtractor
from IMDLBenCo_main.IMDLBenCo.registry import MODELS
from utils.loss import compute_dice_loss, sigmoid_ce_loss
from utils.contrastive_loss_NE import MyContrastiveLoss, ClsContrastiveLoss
from collections import defaultdict

class ConvNeXt(timm.models.convnext.ConvNeXt):
    def __init__(self, conv_pretrain=False):
        """
        初始化 ConvNeXt 模型。

        参数:
            conv_pretrain (bool): 是否加载预训练的 ConvNeXt 权重。
        """
        # 调用父类构造函数，设置模型深度和维度
        super(ConvNeXt, self).__init__(depths=(3, 3, 9, 3), dims=(96, 192, 384, 768))

        # 如果启用预训练，加载预训练权重
        if conv_pretrain:
            print("Loading ConvNeXt pretrained weights.")
            pretrained_model = timm.create_model('convnext_tiny', pretrained=True, pretrained_cfg_overlay=dict(file='./convnext_weight/pytorch_model.bin'))
            self.load_state_dict(pretrained_model.state_dict())

    def forward_features(self, x):
        """
        提取特征。

        参数:
            x (torch.Tensor): 输入张量。

        返回:
            torch.Tensor: 最终特征。
            list: 每个阶段的特征列表。
        """
        x = self.stem(x)  # 通过第一层卷积
        out = []  # 存储每个阶段的特征
        for stage in self.stages:
            x = stage(x)  # 通过每个阶段
            out.append(x)  # 保存特征
        x = self.norm_pre(x)  # 应用归一化
        return x, out

    def forward(self, image):
        feature, out = self.forward_features(image)  # 提取特征
        return feature, out


class CrossModalAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.gamma = nn.Parameter(torch.zeros(1))
        
        self.query = nn.Conv2d(channels, channels//32, 1) 
        self.key = nn.Conv2d(3, channels//32, 1)
        self.value = nn.Conv2d(3, channels//8, 1)
        self.out_conv = nn.Conv2d(channels//8, channels, 1)

    def forward(self, img_feat, noise_feat):
        B, C, H, W = img_feat.size()
        
        Q = self.query(img_feat).view(B, -1, H*W)  # [B, C', N]
        K = self.key(noise_feat).view(B, -1, H*W)  # [B, C', N]
        V = self.value(noise_feat).view(B, -1, H*W) # [B, C'', N]
        
        attn = torch.softmax(Q.transpose(1,2) @ K, dim=-1)  # [B, N, N]
        out = (V @ attn.transpose(1,2)).view(B, -1, H, W)
        
        return img_feat + self.gamma * self.out_conv(out)

class FPNFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 1)
        ])
        self.fusion_conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, features):
        # features: [f1, f2, f3, f4] 对应不同层级的特征
        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, features)]
        
        # 自顶向下融合
        merged = laterals[-1]
        for i in range(len(laterals)-2, -1, -1):
            merged = F.interpolate(merged, scale_factor=2, mode='nearest')
            merged = self.fusion_conv(merged + laterals[i])
        
        return merged  # 输出保持256通道

@MODELS.register_module()
class TamperDetector(nn.Module):
    def __init__(self, num_classes=1, conv_pretrain=True):
        super().__init__()
        # 噪声提取分支
        self.noise_extractor = NoiseExtractor()
        
        self.image_encoder = ConvNeXt(conv_pretrain)
        
        # 跨模态注意力模块
        self.cross_attentions = nn.ModuleList([
            CrossModalAttention(96),
            CrossModalAttention(192),
            CrossModalAttention(384),
            CrossModalAttention(768)
        ])
        
        # 特征金字塔
        self.fpn = nn.ModuleDict({
            'fpn1': nn.Conv2d(96, 96, 1),
            'fpn2': nn.Conv2d(192, 96, 1),
            'fpn3': nn.Conv2d(384, 96, 1),
            'fpn4': nn.Conv2d(768, 96, 1)
        })

        # 注意力模块
        self.attention = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=1),  # 输入为FPN多尺度拼接特征
            nn.ReLU(),
            ChannelAttention(96),                # 通道注意力
            SpatialAttention()                    # 空间注意力
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(96, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv2d(32, num_classes, 1)
        )
        

        self.fpn_fusion = FPNFusion(channels=96)
        self.resize = nn.Upsample(size=(512, 512), mode='bilinear', align_corners=True)
    
    def group_lists_by_label(self, labels, *lists):
        """
        根据标签列表对多个列表进行分组，返回标签数量大于1的组
    
        参数:
            labels: 标签列表
            *lists: 要分组的其他列表，与labels长度相同
    
        返回:
        每个有效标签对应的分组结果列表
        """
        # 检查所有输入列表长度是否一致
        if not all(len(lst) == len(labels) for lst in lists):
            raise ValueError("所有输入列表的长度必须与标签列表相同")
    
        # 按标签分组索引
        groups = defaultdict(list)
        for idx, label in enumerate(labels):
            groups[label].append(idx)
    
        # 筛选标签数量大于1的组
        valid_groups = [indices for indices in groups.values() if len(indices) > 1]
    
        # 根据索引分组每个输入列表
        grouped_lists = []
        for lst in lists:
            grouped = []
            for indices in valid_groups:
                grouped.append([lst[i] for i in indices])
            grouped_lists.append(grouped)
    
        return grouped_lists

    def forward(self,image, mask, cls_label=[], *args, **kwargs):
        # 提取噪声特征
        noise = self.noise_extractor(image)  # [B,3,H,W]
        # 多尺度特征提取与融合
        _, outs = self.image_encoder(image)
        features = []
        for i in range(len(outs)):
            f = outs[i]         
            # 跨模态注意力融合
            noise_resized = F.interpolate(noise, size=f.shape[2:], mode='bilinear', align_corners=False)
            f = self.cross_attentions[i](f, noise_resized)
            
            features.append(f)
        
        # 构建特征金字塔
        fpn_features = []
        for i in range(len(features)):
            fpn_conv = getattr(self.fpn, f'fpn{i+1}')
            fpn_feat = fpn_conv(features[i])
            fpn_features.append(fpn_feat)
        
        # 上采样与融合
        fused = self.fpn_fusion(fpn_features)
        
        # 注意力加权特征
        attn_feat = self.attention(fused)  # [B,256,H/4,W/4]
        
        # 解码输出
        mask_logits = self.decoder(attn_feat)
        mask_logits = self.resize(mask_logits)
        pred_mask = mask_logits
        pred_mask = pred_mask.float()
        mask_pred = torch.sigmoid(pred_mask)
        dice_loss = compute_dice_loss(mask_logits, mask, mask.shape[0])
        bce_loss = sigmoid_ce_loss(mask_logits, mask, mask.shape[0])
        tmp_listxx = []
        tmp_listxx.append(F.normalize(noise.permute(0, 2, 3, 1), dim=3))
        Fo = tmp_listxx
        B, H, W, C = Fo[0].shape

        info_nce_loss = []
        cls_cont_loss = []
        out1x = Fo[0]

        final_listx = []
        mask_listx = []

        for i in range(B):
            tmp_listx = []
            tmp_listx.append(out1x[i])

            final_listx.append(tmp_listx)
            mask_listx.append(mask[i][0])
        
          
        if len(cls_label) > 1:
            noise_list, mg_list = self.group_lists_by_label(cls_label, final_listx, mask_listx)
            for x in range(len(noise_list)):
                noise_l = noise_list[x]
                mg_l = mg_list[x]
                cls_cont_loss.append(ClsContrastiveLoss(noise_l,mg_l))
        
        if len(cls_cont_loss) > 0:
            cls_loss = torch.mean(torch.stack(cls_cont_loss).squeeze())
        else:
            cls_loss = torch.tensor(0.0, device=mask.device)
                

        for idx in range(B):
            Fo_idx = final_listx[idx]
            Mg_idx = mask[idx][0]
    
            # 检查mask是否为全0、全1或只有一个像素点为1
            mask_sum = Mg_idx.sum()
            mask_size = Mg_idx.numel()  # 总像素数
    
            if mask_sum == 0 or mask_sum == mask_size or mask_sum == 1:
                info_nce_loss.append(torch.tensor(0.0, device=Mg_idx.device))
            else:
                info_nce_loss.append(MyContrastiveLoss(Fo_idx, Mg_idx))

        batch_loss = torch.mean(torch.stack(info_nce_loss).squeeze())
        loss1 = 0.7 * dice_loss + 0.3 * bce_loss
        loss2 = 0.1 * batch_loss + 0.1 * cls_loss
        loss = 0.8 * loss1 + 0.2 * loss2

        output_dict = {
            # loss for backward
            "backward_loss": loss,
            # predicted mask, will calculate for metrics automatically
            "pred_mask": mask_pred,
            # predicted binaray label, will calculate for metrics automatically
            "pred_label": None,

            # ----values below is for visualization----
            # automatically visualize with the key-value pairs
            "visual_loss": {
                "predict_loss": loss,
            },

            "visual_image": {
                "pred_mask": mask_pred,
            }
            # -----------------------------------------
        }
        return output_dict

    
# 通道注意力模块
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels//ratio),
            nn.ReLU(),
            nn.Linear(in_channels//ratio, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        out = avg_out + max_out
        return x * out.unsqueeze(2).unsqueeze(3)

# 空间注意力模块
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(combined))
        return x * attn
    
if __name__ == "__main__":
    model = TamperDetector()
    # 输入图像 (假设为 1 张 3 通道 512x512 的图像)
    img1 = torch.randn(1, 3, 512, 512)  # [B, C, H, W]
    
    noise, mask = model(img1, img1)