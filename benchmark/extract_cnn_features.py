#!/usr/bin/env python3
"""
Extract ResNet-18 (ImageNet) penultimate features for CIFAR-10 in a TORCH-ONLY process.

This is a separate script because faiss and torch both bundle OpenMP and crash when imported
in the same process on macOS. Run this first; it writes data/cifar_cnn_feats.npz, which
run_cifar_supervised.py --features cnn then loads (without importing torch).
"""
import os
import pickle

import numpy as np
import torch
import torchvision


def load_raw(d="data/cifar-10-batches-py"):
    X, y = [], []
    for b in ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4",
              "data_batch_5", "test_batch"]:
        with open(os.path.join(d, b), "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        X.append(batch[b"data"])
        y += list(batch[b"labels"])
    return np.vstack(X).astype(np.float32), np.asarray(y, np.int64)


def main():
    X, y = load_raw()
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    imgs = X.reshape(-1, 3, 32, 32) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 512):
            b = torch.from_numpy(imgs[i:i + 512].astype(np.float32))
            b = torch.nn.functional.interpolate(b, size=64, mode="bilinear", align_corners=False)
            out.append(net((b - mean) / std).numpy())
            print(f"\r  {min(i + 512, len(imgs))}/{len(imgs)}", end="", flush=True)
    F = np.vstack(out).astype(np.float32)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)                # standardise
    np.savez("data/cifar_cnn_feats.npz", X=F, y=y)
    print(f"\nwrote data/cifar_cnn_feats.npz  X={F.shape}")


if __name__ == "__main__":
    main()
