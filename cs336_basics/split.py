import numpy as np


def main() -> None:
    tokens = np.memmap("data/tinystories_sample_5M_train.bin", dtype=np.uint16, mode="r")
    split_idx = len(tokens) * 9 // 10
    tokens[:split_idx].tofile("data/train_split.bin")
    tokens[split_idx:].tofile("data/val_split.bin")
    print("数据集切分完成！")


if __name__ == "__main__":
    main()
