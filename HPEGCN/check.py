import pickle
import torch
import tensorflow as tf
# 设置打印选项以显示完整的张量
torch.set_printoptions(threshold=5000)  # 你可以根据需要调整阈值

# 读取 pickle 文件
with open('amazon_ii_constraint_mat', 'rb') as f:
    ii_constraint_mat = pickle.load(f)

# 打印完整内容
# print(ii_constraint_mat)

