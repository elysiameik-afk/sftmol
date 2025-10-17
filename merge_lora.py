#!/usr/bin/env python3
"""
合并LoRA权重到基础模型，生成完整的可用模型
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def merge_lora_to_base_model(
    base_model_path: str,
    lora_path: str,
    output_path: str,
    device: str = "cuda"
):
    """
    合并LoRA权重到基础模型
    
    Args:
        base_model_path: 基础模型路径（如 Qwen/Qwen3-0.6B-Instruct）
        lora_path: LoRA adapter路径（如 saves/qwen3-0.6b/lora/egfr_sft）
        output_path: 输出完整模型的路径
        device: 运行设备
    """
    print("=" * 60)
    print("开始合并LoRA权重到基础模型")
    print("=" * 60)
    
    print(f"\n1. 加载基础模型: {base_model_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True
    )
    
    print(f"\n2. 加载LoRA权重: {lora_path}")
    model = PeftModel.from_pretrained(
        base_model,
        lora_path,
        device_map=device
    )
    
    print("\n3. 合并LoRA权重...")
    # 合并LoRA权重到基础模型
    model = model.merge_and_unload()
    
    print(f"\n4. 保存完整模型到: {output_path}")
    os.makedirs(output_path, exist_ok=True)
    
    # 保存合并后的模型
    model.save_pretrained(
        output_path,
        safe_serialization=True,
        max_shard_size="2GB"
    )
    
    # 保存tokenizer
    print("\n5. 保存tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True
    )
    tokenizer.save_pretrained(output_path)
    
    print("\n" + "=" * 60)
    print("✅ 合并完成！")
    print(f"完整模型已保存到: {output_path}")
    print("=" * 60)
    
    # 显示模型大小
    model_size = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"\n模型参数量: {model_size:.2f}B")
    
    return model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="合并LoRA权重到基础模型")
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen3-0.6B-Instruct",
        help="基础模型路径"
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default="saves/qwen3-0.6b/lora/egfr_sft",
        help="LoRA adapter路径"
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="saves/qwen3-0.6b/full/egfr_sft_merged",
        help="输出完整模型路径"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="运行设备 (cuda/cpu)"
    )
    
    args = parser.parse_args()
    
    merge_lora_to_base_model(
        base_model_path=args.base_model,
        lora_path=args.lora_path,
        output_path=args.output_path,
        device=args.device
    )
    
    print("\n✅ 现在可以使用标准transformers加载模型:")
    print(f"from transformers import AutoModelForCausalLM")
    print(f"model = AutoModelForCausalLM.from_pretrained('{args.output_path}')")

