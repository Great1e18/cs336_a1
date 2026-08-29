import numpy as np

# 读取你的原始数据集
data = np.fromfile("data/tinystories_sample_5M_train.bin", dtype=np.uint16)

# 按 9:1 切分
split_idx = int(len(data) * 0.9)
train_data = data[:split_idx]
val_data = data[split_idx:]

# 保存为两个文件
train_data.tofile("data/train_split.bin")
val_data.tofile("data/val_split.bin")

print("数据集切分完成！")