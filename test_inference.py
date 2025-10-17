#!/usr/bin/env python3
"""
测试EGFR分子生成模型的推理效果
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model(model_path: str, device: str = "cuda"):
    """加载模型和tokenizer"""
    print(f"加载模型: {model_path}")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    print(f"✅ 模型加载完成 ({sum(p.numel() for p in model.parameters())/1e9:.2f}B 参数)")
    return model, tokenizer


def generate_molecule(
    model,
    tokenizer,
    instruction: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True
):
    """生成分子SMILES"""
    # 构建prompt（使用Qwen3格式）
    messages = [
        {"role": "user", "content": instruction}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # 生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # 解码
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    ).strip()
    
    return response


def extract_smiles(response: str) -> str:
    """从响应中提取SMILES"""
    import re
    # 尝试提取<SMILES>标签内的内容
    match = re.search(r'<SMILES>\s*(.*?)\s*</SMILES>', response)
    if match:
        return match.group(1)
    return response


def test_model(model_path: str):
    """测试模型的生成效果"""
    print("=" * 80)
    print("EGFR分子生成模型推理测试")
    print("=" * 80)
    
    # 加载模型
    model, tokenizer = load_model(model_path)
    
    # 测试用的5个提示词
    test_prompts = [
        "Design a highly potent EGFR inhibitor for non-small cell lung cancer treatment",
        "Generate a moderately potent EGFR-targeted small molecule with excellent drug-likeness",
        "Create a potent EGFR inhibitor with low molecular weight and good oral absorption",
        "Develop an EGFR-targeted drug with IC50 < 1.0e-08 nM",
        "Synthesize a moderately lipophilic EGFR inhibitor for NSCLC therapy"
    ]
    
    print(f"\n开始测试 {len(test_prompts)} 个提示词...\n")
    
    results = []
    for i, prompt in enumerate(test_prompts, 1):
        print("=" * 80)
        print(f"测试 {i}/{len(test_prompts)}")
        print("-" * 80)
        print(f"📝 Prompt: {prompt}")
        print("-" * 80)
        
        # 生成
        response = generate_molecule(
            model, 
            tokenizer, 
            prompt,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9
        )
        
        # 提取SMILES
        smiles = extract_smiles(response)
        
        print(f"🧬 Response: {response}")
        print(f"💊 SMILES: {smiles}")
        print(f"📏 Length: {len(smiles)} characters")
        
        results.append({
            "prompt": prompt,
            "response": response,
            "smiles": smiles
        })
        
        print()
    
    print("=" * 80)
    print("✅ 测试完成！")
    print("=" * 80)
    
    # 总结
    print("\n📊 生成结果摘要:")
    print("-" * 80)
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['smiles'][:60]}{'...' if len(result['smiles']) > 60 else ''}")
    
    print("\n💡 提示: 你可以使用RDKit验证SMILES的有效性:")
    print("from rdkit import Chem")
    print("mol = Chem.MolFromSmiles(smiles)")
    print("if mol: print('Valid SMILES!')")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="测试EGFR分子生成模型")
    parser.add_argument(
        "--model-path",
        type=str,
        default="saves/qwen3-0.6b/full/egfr_sft_merged",
        help="合并后的完整模型路径"
    )
    
    args = parser.parse_args()
    
    results = test_model(args.model_path)

