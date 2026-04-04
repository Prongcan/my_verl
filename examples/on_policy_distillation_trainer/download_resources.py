#!/usr/bin/env python3
"""
下载 On-Policy Distillation 所需的模型和数据集
"""

import os

# 将 huggingface 请求切换到国内镜像，避免直连失败
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download
from datasets import load_dataset
import shutil

# ==================== 配置路径 ====================
BASE_DIR = "/data3/peirongcan/SDPO"
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

# ==================== 模型列表 ====================
MODELS = [
    {
        "repo_id": "Qwen/Qwen3-VL-2B-Instruct",
        "local_dir": os.path.join(MODELS_DIR, "Qwen/Qwen3-VL-2B-Instruct"),
    },
    {
        "repo_id": "Qwen/Qwen3-VL-4B-Instruct",
        "local_dir": os.path.join(MODELS_DIR, "Qwen/Qwen3-VL-4B-Instruct"),
    },
]

# ==================== 数据集 ====================
DATASET = {
    "repo_id": "hiyouga/geometry3k",
    "local_dir": os.path.join(DATA_DIR, "geo3k"),
}


def download_models():
    """下载所有模型"""
    print("=" * 60)
    print("开始下载模型...")
    print("=" * 60)

    for model in MODELS:
        print(f"\n下载模型: {model['repo_id']}")
        print(f"目标路径: {model['local_dir']}")

        os.makedirs(os.path.dirname(model["local_dir"]), exist_ok=True)

        snapshot_download(
            repo_id=model["repo_id"],
            local_dir=model["local_dir"],
        )
        print(f"✓ 模型 {model['repo_id']} 下载完成")


def convert_to_verl_format(example):
    """将 geometry3k 格式转换为 verl 期望的格式

    geometry3k 原始格式:
        - images: 图像列表
        - problem: 问题字符串 (如 "<image>Find x.")
        - answer: 答案字符串

    verl 期望格式:
        - images: 图像列表
        - prompt: 消息列表 [{"role": "user", "content": "<image>Find x."}]
        - answer: 答案字符串 (可选，用于评估)
    """
    return {
        "images": example["images"],
        "prompt": [{"role": "user", "content": example["problem"]}],
        "answer": example["answer"],
    }


def download_dataset():
    """下载数据集并保存为 parquet 格式"""
    print("\n" + "=" * 60)
    print("开始下载数据集...")
    print("=" * 60)

    repo_id = DATASET["repo_id"]
    local_dir = DATASET["local_dir"]

    print(f"\n下载数据集: {repo_id}")
    print(f"目标路径: {local_dir}")

    os.makedirs(local_dir, exist_ok=True)

    # 加载数据集
    dataset = load_dataset(repo_id)

    # 转换为 verl 期望的格式并保存
    if "train" in dataset:
        train_path = os.path.join(local_dir, "train.parquet")
        train_dataset = dataset["train"].map(convert_to_verl_format, remove_columns=["problem"])
        train_dataset.to_parquet(train_path)
        print(f"✓ 训练集保存到: {train_path} ({len(train_dataset)} 条)")

    # test split (优先使用 test split，如果没有则使用 validation)
    if "test" in dataset:
        test_path = os.path.join(local_dir, "test.parquet")
        test_dataset = dataset["test"].map(convert_to_verl_format, remove_columns=["problem"])
        test_dataset.to_parquet(test_path)
        print(f"✓ 测试集保存到: {test_path} ({len(test_dataset)} 条)")
    elif "validation" in dataset:
        test_path = os.path.join(local_dir, "test.parquet")
        val_dataset = dataset["validation"].map(convert_to_verl_format, remove_columns=["problem"])
        val_dataset.to_parquet(test_path)
        print(f"✓ 验证集保存为测试集: {test_path} ({len(val_dataset)} 条)")

    print(f"\n✓ 数据集 {repo_id} 下载完成")


def main():
    print("=" * 60)
    print("On-Policy Distillation 资源下载脚本")
    print("=" * 60)

    # 创建目录
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # 下载模型
    download_models()

    # 下载数据集
    download_dataset()

    print("\n" + "=" * 60)
    print("所有资源下载完成！")
    print("=" * 60)
    print(f"\n模型路径: {MODELS_DIR}")
    print(f"数据集路径: {DATA_DIR}")
    print("\n请使用以下环境变量运行脚本:")
    print(f"  export DATA_PATH={DATA_DIR}")
    print(f"  export MODEL_PATH={MODELS_DIR}")


if __name__ == "__main__":
    main()
