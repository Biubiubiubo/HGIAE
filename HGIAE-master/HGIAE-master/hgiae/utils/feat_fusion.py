import numpy as np
from scipy.stats import norm
import torch
import numpy as np
from sklearn.decomposition import PCA
import random
# ---- utils ----

# ---------------

def fusion(A, B, C, rate=None, store=False):
    seed = 19981003
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.determinstic = True
    if rate is None:
        if C is None:

            # 计算 A 和 B 的归一化，避免除以 0
            A_norm = A / (np.sum(A) + 1e-10)  # 使用一个小值防止总和为 0
            B_norm = B / (np.sum(B) + 1e-10)

            # 定义较大的 epsilon 避免 log(0)
            epsilon = 1e-10

            # 计算信息熵，处理 NaN
            entropy_A = -np.nansum(A_norm * np.log(A_norm + epsilon)) / np.log(len(A[0]))
            entropy_B = -np.nansum(B_norm * np.log(B_norm + epsilon)) / np.log(len(B[0]))

            # 计算权重（熵越小权重越高）
            weight_A = 1 - entropy_A
            weight_B = 1 - entropy_B

            # 归一化权重
            total_weight = weight_A + weight_B
            weight_A /= total_weight
            weight_B /= total_weight

            fused_feature =  weight_A * A + weight_B * B
            print(f"权重分别为: {weight_A}, {weight_B}")
        else:
            # 计算 A, B 和 C 的归一化，避免除以 0
            A_norm = A / (np.sum(A) + 1e-10)
            B_norm = B / (np.sum(B) + 1e-10)
            C_norm = C / (np.sum(C) + 1e-10)

            # 定义较大的 epsilon 避免 log(0)
            epsilon = 1e-10

            # 计算信息熵，处理 NaN
            entropy_A = -np.nansum(A_norm * np.log(A_norm + epsilon)) / np.log(len(A[0]))
            entropy_B = -np.nansum(B_norm * np.log(B_norm + epsilon)) / np.log(len(B[0]))
            entropy_C = -np.nansum(C_norm * np.log(C_norm + epsilon)) / np.log(len(C[0]))

            # 计算权重（熵越小权重越高）
            weight_A = 1 - entropy_A
            weight_B = 1 - entropy_B
            weight_C = 1 - entropy_C

            # 归一化权重
            total_weight = weight_A + weight_B + weight_C
            weight_A /= total_weight
            weight_B /= total_weight
            weight_C /= total_weight

            # 计算融合后的特征
            fused_feature = weight_A * A + weight_B * B + weight_C* C
            print(f"权重分别为: {weight_A}, {weight_B}, 和 {weight_C}")
    else:
        fused_feature = rate[0] * A + rate[1] * B
    if store:
        np.savez('../data/fused_feature.npz', fused_feature=fused_feature)
    return torch.from_numpy(fused_feature).to(device='cuda:0')

# 假设 A 和 B 是两个形状为 [1, 1902] 的特征向量
# A = np.load('../data/pca_512.npz')['embeds']   # 示例特征 A
# B = np.load('../data/p_add.npz')['p_feat']  # 示例特征 B
# C = torch.load('../data/feat_merge_doutouying.pt').detach().cpu().numpy()
# # B = torch.load('../data/feat_merge_doutouying.pt').detach().cpu().numpy()
# fusion(A, B, C=None, rate=None, store=True)

def fusion_four(A, B, C, D, rate=None, store=False):
    if rate is None:
        # 计算 A, B 和 C 的归一化，避免除以 0
        A_norm = A / (np.sum(A) + 1e-10)
        B_norm = B / (np.sum(B) + 1e-10)
        C_norm = C / (np.sum(C) + 1e-10)
        D_norm = D / (np.sum(D) + 1e-10)
        # 定义较大的 epsilon 避免 log(0)
        epsilon = 1e-10

        # 计算信息熵，处理 NaN
        entropy_A = -np.nansum(A_norm * np.log(A_norm + epsilon)) / np.log(len(A[0]))
        entropy_B = -np.nansum(B_norm * np.log(B_norm + epsilon)) / np.log(len(B[0]))
        entropy_C = -np.nansum(C_norm * np.log(C_norm + epsilon)) / np.log(len(C[0]))
        entropy_D = -np.nansum(D_norm * np.log(D_norm + epsilon)) / np.log(len(D[0]))
        # 计算权重（熵越小权重越高）
        weight_A = 1 - entropy_A
        weight_B = 1 - entropy_B
        weight_C = 1 - entropy_C
        weight_D = 1 - entropy_D

        # 归一化权重
        total_weight = weight_A + weight_B + weight_C + weight_D
        weight_A /= total_weight
        weight_B /= total_weight
        weight_C /= total_weight
        weight_D /= total_weight
        # 计算融合后的特征
        fused_feature = weight_A * A + weight_B * B + weight_C * C + weight_D* D
        print(f"权重分别为: {weight_A}, {weight_B}, 和 {weight_C} {weight_D}")
    else:
        fused_feature = rate[0] * A + rate[1] * B
    if store:
        np.savez('../data/fused_feature.npz', fused_feature=fused_feature)
    return torch.from_numpy(fused_feature).to(device='cuda:0')

