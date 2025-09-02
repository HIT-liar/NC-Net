import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_wavelets as wavelets
import numpy as np

class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.minus1 = (torch.ones(self.in_channels, self.out_channels, 1) * -1.000)

        super().__init__()
        
        self.kernel = nn.Parameter(torch.rand(self.in_channels, self.out_channels, kernel_size ** 2 - 1),
                                   requires_grad=True)

    def bayarConstraint(self):
        self.kernel.data = self.kernel.data.div(self.kernel.data.sum(-1, keepdims=True))
        ctr = self.kernel_size ** 2 // 2
        real_kernel = torch.cat((self.kernel[:, :, :ctr], self.minus1.to(self.kernel.device), self.kernel[:, :, ctr:]), dim=2)
        real_kernel = real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        return real_kernel

    def forward(self, x):
        kernel = self.bayarConstraint()
        x = F.conv2d(x, kernel, stride=self.stride, padding=self.padding)
        return x
    
class FeatureGatingModule(nn.Module):
    """特征门控模块，动态控制两个特征的贡献"""
    def __init__(self, feature_size):
        super(FeatureGatingModule, self).__init__()
        
        # 门控网络
        self.gate_network = nn.Sequential(
            nn.Conv2d(feature_size*2, feature_size, kernel_size=1),
            nn.BatchNorm2d(feature_size),
            nn.ReLU(),
            nn.Conv2d(feature_size, 2, kernel_size=1),  # 输出两个门控值
            nn.Sigmoid()
        )
    
    def forward(self, feat1, feat2):
        """
        feat1: Bayar卷积特征
        feat2: DWT变换特征
        """
        # 计算门控信号
        combined = torch.cat([feat1, feat2], dim=1)  # 通道维度拼接
        gates = self.gate_network(combined)
        
        # 分离两个门控值
        gate1, gate2 = gates.chunk(2, dim=1)
        
        # 应用门控
        gated_feat1 = feat1 * gate1
        gated_feat2 = feat2 * gate2
        
        # 融合特征
        fused_features = gated_feat1 + gated_feat2
        
        return fused_features, gates


class NoiseExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.bayar_conv = nn.Sequential(
            BayarConv2d(3, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.transform = wavelets.DWTForward(J=1, wave='haar')
        self.dwt_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.feature_gating = FeatureGatingModule(32)
        self.output_conv = nn.Sequential(
            nn.Conv2d(32, 3, 3, padding=1)
        )

    def forward(self, x):
        bayar_feat = self.bayar_conv(x)
        Yl, Yh = self.transform(x)
        hh_feat = Yh[0][:, :, 2, :, :] #HH 子带
        hh_feat = self.dwt_conv(hh_feat)
        if bayar_feat.size() != hh_feat.size():
            hh_feat = F.interpolate(hh_feat, size=bayar_feat.shape[2:], mode='bilinear', align_corners=False)
            
        fused_features, gates = self.feature_gating(bayar_feat, hh_feat)
        final_feat = self.output_conv(fused_features)
        
        return final_feat  
    
if __name__ == "__main__":
    model = NoiseExtractor()
    img1 = torch.randn(1, 3, 512, 512)  # [B, C, H, W]
    model(img1)