import torch 
import torch.nn.functional as F

def compute_dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale=1000,  # 100000.0,
    eps=1e-6,
):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of shape [B, C, H, W].
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        num_masks: The number of masks to normalize the loss.
        scale: Scaling factor for the inputs and targets.
        eps: A small constant to avoid division by zero.
    """
    inputs = torch.sigmoid(inputs)
    # 检查 targets 是否纯 0 或纯 1
    is_zero_mask = (targets.sum(dim=(2, 3)) == 0)  # 判断每个样本是否纯 0，形状为 [B, C]

    # 如果 targets 纯 0，将其转换为纯 1，并对 inputs 取反
    if is_zero_mask.any():
        inputs = inputs.clone()  # 创建 inputs 的副本，避免就地操作
        inputs[is_zero_mask] = 1 - inputs[is_zero_mask]  # 对纯 0 的样本取反
        targets[is_zero_mask] = 1  # 将纯 0 的 mask 转换为纯 1

    # Flatten the spatial dimensions (H, W) for each batch and channel
    inputs = inputs.flatten(2, 3)  # 形状变为 [B, C, H*W]
    targets = targets.flatten(2, 3)  # 形状变为 [B, C, H*W]

    # Compute the numerator and denominator for the DICE loss
    numerator = 2 * (inputs / scale * targets).sum(-1)  # 形状为 [B, C]
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)  # 形状为 [B, C]

    # Compute the DICE loss
    loss = 1 - (numerator + eps) / (denominator + eps)  # 形状为 [B, C]
    loss = loss.sum() / (num_masks + 1e-8)  # 归一化，得到标量损失值

    return loss


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1).mean(1).sum() / (num_masks + 1e-8)
    return loss