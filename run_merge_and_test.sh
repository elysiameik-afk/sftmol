#!/bin/bash

# EGFR模型合并和测试脚本

set -e

echo "========================================"
echo "EGFR LoRA模型合并与测试"
echo "========================================"

# 配置路径
BASE_MODEL="Qwen/Qwen3-0.6B-Instruct"
LORA_PATH="saves/qwen3-0.6b/lora/egfr_sft"
OUTPUT_PATH="saves/qwen3-0.6b/full/egfr_sft_merged"

echo ""
echo "配置:"
echo "  基础模型: $BASE_MODEL"
echo "  LoRA路径: $LORA_PATH"
echo "  输出路径: $OUTPUT_PATH"
echo ""

# 步骤1: 合并LoRA
echo "========================================="
echo "步骤1: 合并LoRA权重到基础模型"
echo "========================================="
python merge_lora.py \
    --base-model "$BASE_MODEL" \
    --lora-path "$LORA_PATH" \
    --output-path "$OUTPUT_PATH"

if [ $? -ne 0 ]; then
    echo "❌ 合并失败"
    exit 1
fi

echo ""
echo "✅ 合并完成！"
echo ""

# 步骤2: 测试推理
echo "========================================="
echo "步骤2: 测试模型推理"
echo "========================================="
python test_inference.py --model-path "$OUTPUT_PATH"

if [ $? -ne 0 ]; then
    echo "❌ 测试失败"
    exit 1
fi

echo ""
echo "========================================="
echo "✅ 全部完成！"
echo "========================================="
echo ""
echo "完整模型路径: $OUTPUT_PATH"
echo ""
echo "现在可以在VERL中使用此模型进行RL训练:"
echo "  model_path: $OUTPUT_PATH"
echo ""

