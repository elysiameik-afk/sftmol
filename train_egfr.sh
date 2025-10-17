#!/bin/bash

# EGFR分子生成模型训练脚本
# 使用Qwen3-0.6B进行LoRA微调

set -e

echo "=========================================="
echo "EGFR分子生成模型训练"
echo "=========================================="

# 检查数据文件
if [ ! -f "data/egfr_molecules_train.json" ] || [ ! -f "data/egfr_molecules_val.json" ]; then
    echo "错误: 训练数据文件不存在!"
    echo "请先运行数据转换脚本:"
    echo "  python scripts/convert_egfr_data.py your_data.csv"
    exit 1
fi

# 检查wandb登录状态
echo ""
echo "检查wandb配置..."
if [ -z "$WANDB_API_KEY" ]; then
    echo "警告: 未设置WANDB_API_KEY环境变量"
    echo "请运行以下命令之一:"
    echo "  1. export WANDB_API_KEY=your_api_key"
    echo "  2. wandb login"
    echo ""
    read -p "是否继续训练? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 检查GPU
echo ""
echo "检查GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
    echo ""
else
    echo "警告: 未检测到nvidia-smi命令"
fi

# 显示训练配置
echo ""
echo "训练配置:"
echo "  模型: Qwen3-0.6B-Instruct"
echo "  方法: LoRA微调 (rank=16, alpha=32)"
echo "  训练集: egfr_molecules_train"
echo "  验证集: egfr_molecules_val"
echo "  Batch size: 8 (per device)"
echo "  Gradient accumulation: 4 (effective batch=32)"
echo "  学习率: 5e-5"
echo "  训练轮数: 5"
echo "  日志: wandb"
echo "  输出目录: saves/qwen3-0.6b/lora/egfr_sft"
echo ""

# 确认开始训练
read -p "开始训练? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "训练已取消"
    exit 1
fi

# 开始训练
echo ""
echo "开始训练..."
echo "=========================================="

llamafactory-cli train examples/train_lora/qwen3_egfr_sft.yaml

echo ""
echo "=========================================="
echo "训练完成!"
echo "模型保存在: saves/qwen3-0.6b/lora/egfr_sft"
echo "=========================================="


