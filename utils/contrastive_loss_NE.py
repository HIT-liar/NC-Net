import torch
import torch.nn as nn
import torch.nn.functional as F


class MyInfoNCE(nn.Module):
    """
    Calculates the InfoNCE loss for self-supervised learning.
    This contrastive loss enforces the embeddings of similar (positive) samples to be close
        and those of different (negative) samples to be distant.

    References:
        https://arxiv.org/abs/1807.03748v2
        https://arxiv.org/abs/2010.05113

    Args:
        temperature: Logits are divided by temperature before calculating the cross entropy.
        reduction: Reduction method applied to the output.
            Value must be one of ['none', 'sum', 'mean'].
            See torch.nn.functional.cross_entropy for more details about each option.
        negative_mode: Determines how the (optional) negative_keys are handled.
            Value must be one of ['paired', 'unpaired'].
            If 'paired', then each query sample is paired with a number of negative keys.
            Comparable to a triplet loss, but with multiple negatives per sample.
            If 'unpaired', then the set of negative keys are all unrelated to any positive key.

    Input shape:
        query: (N, D) Tensor with query samples (e.g. embeddings of the input).
        positive_key: (N, D) Tensor with positive samples (e.g. embeddings of augmented input).
        negative_keys (optional): Tensor with negative samples (e.g. embeddings of other inputs)
            If negative_mode = 'paired', then negative_keys is a (N, M, D) Tensor.
            If negative_mode = 'unpaired', then negative_keys is a (M, D) Tensor.
            If None, then the negative keys for a sample are the positive keys for the other samples.

    Returns:
         Value of the InfoNCE Loss.

    """

    def __init__(self, temperature=0.1, reduction='mean', negative_mode='unpaired', metric='cosine', hyp_c=0):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
        self.negative_mode = negative_mode
        self.metric = metric
        self.hyp_c = hyp_c

    def forward(self, query, positive_key, negative_keys=None):
        return info_nce(query, positive_key, negative_keys,
                        temperature=self.temperature,
                        reduction=self.reduction,
                        negative_mode=self.negative_mode, metric=self.metric, hyp_c=self.hyp_c)


def info_nce(query, positive_key, negative_keys=None, temperature=0.1, reduction='mean', negative_mode='unpaired',
             metric='cosine', hyp_c=0):
    # Check input dimensionality.
    if query.dim() != 2:
        raise ValueError('<query> must have 2 dimensions.')
    if positive_key.dim() != 2:
        raise ValueError('<positive_key> must have 2 dimensions.')
    if negative_keys is not None:
        if negative_mode == 'unpaired' and negative_keys.dim() != 2:
            raise ValueError("<negative_keys> must have 2 dimensions if <negative_mode> == 'unpaired'.")
        if negative_mode == 'paired' and negative_keys.dim() != 3:
            raise ValueError("<negative_keys> must have 3 dimensions if <negative_mode> == 'paired'.")

    # Check matching number of samples.
    if len(query) != len(positive_key):
        raise ValueError('<query> and <positive_key> must must have the same number of samples.')
    if negative_keys is not None:
        if negative_mode == 'paired' and len(query) != len(negative_keys):
            raise ValueError(
                "If negative_mode == 'paired', then <negative_keys> must have the same number of samples as <query>.")

    # Embedding vectors should have same number of components.
    if query.shape[-1] != positive_key.shape[-1]:
        raise ValueError('Vectors of <query> and <positive_key> should have the same number of components.')
    if negative_keys is not None:
        if query.shape[-1] != negative_keys.shape[-1]:
            raise ValueError('Vectors of <query> and <negative_keys> should have the same number of components.')

    # Normalize to unit vectors
    if metric=='cosine':
        assert not torch.isnan(query).any(), "输入含NaN!"
        assert not torch.isinf(query).any(), "输入含Inf!"
        assert not torch.isnan(positive_key).any(), "输入含NaN!"
        assert not torch.isinf(positive_key).any(), "输入含Inf!"
        query, positive_key, negative_keys = normalize(query, positive_key, negative_keys)
        assert not torch.isnan(query).any(), "输入含NaN!"
        assert not torch.isinf(query).any(), "输入含Inf!"
        assert not torch.isnan(positive_key).any(), "输入含NaN!"
        assert not torch.isinf(positive_key).any(), "输入含Inf!"
    if negative_keys is not None:
        sim_matrix = my_distance(query, query, metric, hyp_c=0)
        assert not torch.isnan(sim_matrix).any(), "输入含NaN!"
        assert not torch.isinf(sim_matrix).any(), "输入含Inf!"
        mask = (torch.ones_like(sim_matrix) - torch.eye(sim_matrix.shape[0], device=sim_matrix.device)).bool()
        sim_matrix = sim_matrix.masked_select(mask).view(sim_matrix.shape[0], -1)
        assert not torch.isnan(sim_matrix).any(), "输入含NaN!"
        assert not torch.isinf(sim_matrix).any(), "输入含Inf!"

        positive_logit = torch.mean(sim_matrix, dim=1, keepdim=True)
        assert not torch.isnan(positive_logit).any(), "输入含NaN!"
        assert not torch.isinf(positive_logit).any(), "输入含Inf!"
        if negative_mode == 'unpaired':
            # Cosine between all query-negative combinations
            negative_logits = my_distance(query, negative_keys, metric, hyp_c=0)
            assert not torch.isnan(negative_logits).any(), "输入含NaN!"
            assert not torch.isinf(negative_logits).any(), "输入含Inf!"

        elif negative_mode == 'paired':
            query = query.unsqueeze(1)
            negative_logits = query @ transpose(negative_keys)
            negative_logits = negative_logits.squeeze(1)

        # First index in last dimension are the positive samples
        logits = torch.cat([positive_logit, negative_logits], dim=1)
        labels = torch.zeros(len(logits), dtype=torch.long, device=query.device)
        assert not torch.isnan(logits).any(), "输入含NaN!"
        assert not torch.isinf(labels).any(), "输入含Inf!"
    else:
        # Negative keys are implicitly off-diagonal positive keys.

        # Cosine between all combinations
        logits = query @ transpose(positive_key)

        # Positive keys are the entries on the diagonal
        labels = torch.arange(len(query), device=query.device)
    
    loss = F.cross_entropy(logits / temperature, labels, reduction=reduction)
    assert not torch.isnan(loss).any(), "输入含NaN!"
    assert not torch.isinf(loss).any(), "输入含Inf!"
    return loss


def my_distance(x, y, metric='cosine', hyp_c=0):
    if metric == 'cosine':
        return torch.mm(x, y.t())
    else:
        return torch.cdist(x, y)


def transpose(x):
    return x.transpose(-2, -1)


def normalize(*xs):
    return [None if x is None else F.normalize(x, dim=-1) for x in xs]


myInfoNCE = MyInfoNCE(metric='cosine', hyp_c=0)


# intra-image loss
def intra_infonce_loss(Features, GTs):
    Feature = Features[0]
    GT = GTs[0]
    
    # 输入验证
    assert not torch.isnan(Feature).any(), "输入含NaN!"
    assert not torch.isinf(Feature).any(), "输入含Inf!"
    assert not torch.isnan(GT).any(), "GT含NaN!"
    assert not torch.isinf(GT).any(), "GT含Inf!"
    
    # 计算GT中0和1的数量
    count_0 = (GT == 0).sum().item()
    count_1 = (GT == 1).sum().item()
    
    # 确定dict_size（至少为2）
    dict_size = min(5000, min(count_0, count_1))
    dict_size = max(2, dict_size)  # 确保至少为2
    
    # 安全采样函数
    def safe_sample(tensor, sample_size):
        n = tensor.size(0)
        if n == 0:
            raise ValueError("尝试从空张量采样！")
        if n >= sample_size:
            return tensor[torch.randperm(n)[:sample_size]]
        else:
            # 不足时重复采样
            indices = torch.randint(0, n, (sample_size,))
            return tensor[indices]
    
    # 获取query和negative样本
    negative = Feature[GT == 0]
    query = Feature[GT == 1]

    
    try:
        query_sample = safe_sample(query, dict_size)
        negative_sample = safe_sample(negative, dict_size)
    except ValueError as e:
        print(f"采样失败: {str(e)} count_0={count_0}, count_1={count_1}")
        return torch.tensor(0.0, device=Feature.device)  # 返回0损失或自定义处理
    
    # 计算损失
    loss = myInfoNCE(query_sample, query_sample, negative_sample)
    
    # 损失值验证
    if torch.isnan(loss) or torch.isinf(loss):
        print(f"损失值为NaN/Inf! query_sample: {query_sample.shape}, negative_sample: {negative_sample.shape}")
        return torch.tensor(0.0, device=Feature.device)
    
    return loss

def cls_infonce_loss(Features, GTs):
    pos = None
    
    # 安全采样函数
    def safe_sample(tensor, sample_size):
        n = tensor.size(0)
        if n == 0:
            raise ValueError("尝试从空张量采样！")
        if n >= sample_size:
            return tensor[torch.randperm(n)[:sample_size]]
        else:
            # 不足时重复采样
            indices = torch.randint(0, n, (sample_size,))
            return tensor[indices]
        
    for idx in range(len(GTs)):
        Feature = Features[idx][0]
        GT = GTs[idx]
        if pos is None:
            pos = Feature[GT == 0]
        else:
            pos = torch.cat([pos, Feature[GT==0]], dim=0)
    
    if pos is not None:
        query_sample = safe_sample(pos, 10000)
        loss = myInfoNCE(query_sample, query_sample)
        return loss
    else:
        return torch.tensor(0.0, device=Feature.device)
        


def MyContrastiveLoss(FeaturesX, GT, hyp_c=0):
    H, W = GT.shape
    mask = F.interpolate(GT.unsqueeze(0).unsqueeze(0), size=(512, 512), mode='nearest').squeeze()
    GTs = [mask]
    intro_loss = intra_infonce_loss(FeaturesX, GTs)

    return intro_loss 

def ClsContrastiveLoss(FeaturesX, GT, hyp_c=0):
    H, W = GT[0].shape
    gl = []
    for i in range(len(GT)):
        gl.append(F.interpolate(GT[i].unsqueeze(0).unsqueeze(0), size=(512, 512), mode='nearest').squeeze())
    return cls_infonce_loss(FeaturesX, gl)