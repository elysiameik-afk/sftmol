#!/usr/bin/env python3
"""
将EGFR抑制剂CSV数据转换为LLaMA-Factory训练格式
"""
import pandas as pd
import json
import random
import argparse
from pathlib import Path


def classify_potency(ic50_nm):
    """根据IC50值分类药效强度"""
    if ic50_nm < 0.01:
        return "高效", "highly potent"
    elif ic50_nm < 1:
        return "强效", "potent"
    elif ic50_nm < 100:
        return "中等效力", "moderately potent"
    else:
        return "弱效", "weak"


def classify_mw(mw):
    """根据分子量分类"""
    if mw < 300:
        return "小分子量"
    elif mw < 500:
        return "中等分子量"
    else:
        return "大分子量"


def classify_logp(logp):
    """根据LogP值分类亲脂性"""
    if logp < 1:
        return "亲水性"
    elif logp < 3:
        return "中等亲脂性"
    else:
        return "高亲脂性"


def classify_qed(qed):
    """根据QED值分类类药性"""
    if qed >= 0.7:
        return "优秀的类药性"
    elif qed >= 0.5:
        return "良好的类药性"
    elif qed >= 0.3:
        return "一般的类药性"
    else:
        return "较差的类药性"


def classify_tpsa(tpsa):
    """根据TPSA值分类"""
    if tpsa < 60:
        return "低极性表面积，易于透膜"
    elif tpsa < 140:
        return "中等极性表面积，口服吸收良好"
    else:
        return "高极性表面积"


def generate_instruction(row):
    """根据分子属性生成多样化的instruction"""
    potency_cn, potency_en = classify_potency(row['ic50_nM'])
    mw_desc = classify_mw(row['MW'])
    logp_desc = classify_logp(row['LogP'])
    qed_desc = classify_qed(row['QED'])
    tpsa_desc = classify_tpsa(row['TPSA'])
    
    # 多样化的instruction模板
    templates = [
        f"设计一个{potency_cn}的EGFR抑制剂用于非小细胞肺癌治疗",
        f"生成一个{potency_cn}的EGFR靶点小分子药物，要求{mw_desc}",
        f"请提供一个用于肺癌治疗的EGFR抑制剂，具有{qed_desc}",
        f"构建一个{potency_cn}的EGFR抑制剂分子，{logp_desc}，{mw_desc}",
        f"生成一个EGFR靶点药物分子，IC50小于{row['ic50_nM']:.2e} nM，{qed_desc}",
        f"设计一个{mw_desc}的EGFR抑制剂，{tpsa_desc}",
        f"提供一个{potency_cn}的非小细胞肺癌治疗药物，{logp_desc}",
        f"生成一个EGFR抑制剂，pIC50大于{row['pIC50']:.1f}，{qed_desc}",
        f"构建一个{potency_cn}的EGFR靶点小分子，分子量约{row['MW']:.0f}",
        f"设计一个用于肺癌的EGFR抑制剂，{potency_cn}，{tpsa_desc}",
        # 英文模板
        f"Design a {potency_en} EGFR inhibitor for non-small cell lung cancer treatment",
        f"Generate a {potency_en} EGFR-targeted small molecule with {qed_desc}",
        f"Provide an EGFR inhibitor molecule with {logp_desc} and {mw_desc}",
        f"Create a {potency_en} EGFR inhibitor for lung cancer therapy",
        f"Build an EGFR-targeted drug molecule with IC50 < {row['ic50_nM']:.2e} nM",
        # 更详细的中文模板
        f"生成一个EGFR抑制剂用于肺癌治疗，要求：{potency_cn}（IC50={row['ic50_nM']:.2e} nM），{qed_desc}",
        f"设计EGFR靶点药物，需满足：{mw_desc}，{logp_desc}，{tpsa_desc}",
        f"构建肺癌治疗用EGFR抑制剂，药效要求{potency_cn}，分子性质要求{qed_desc}",
    ]
    
    return random.choice(templates)


def convert_csv_to_alpaca(csv_path, output_path):
    """转换CSV数据为Alpaca格式的JSON"""
    print(f"读取数据文件: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"数据集大小: {len(df)} 条记录")
    print(f"数据列: {list(df.columns)}")
    
    # 检查必需的列
    required_cols = ['canonical_smiles', 'ic50_nM', 'pIC50', 'MW', 'LogP', 'QED', 'TPSA']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"警告: 缺失列 {missing_cols}，尝试继续处理...")
    
    # 过滤掉无效数据
    df = df.dropna(subset=['canonical_smiles'])
    print(f"去除无效SMILES后: {len(df)} 条记录")
    
    # 转换为Alpaca格式
    alpaca_data = []
    for idx, row in df.iterrows():
        try:
            instruction = generate_instruction(row)
            output = f"<SMILES>{row['canonical_smiles']}</SMILES>"
            
            alpaca_data.append({
                "instruction": instruction,
                "input": "",
                "output": output
            })
        except Exception as e:
            print(f"处理第 {idx} 行时出错: {e}")
            continue
    
    # 保存为JSON
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(alpaca_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n转换完成!")
    print(f"输出文件: {output_path}")
    print(f"总共转换: {len(alpaca_data)} 条训练样本")
    
    # 显示示例
    print("\n前3个样本示例:")
    for i, sample in enumerate(alpaca_data[:3], 1):
        print(f"\n样本 {i}:")
        print(f"Instruction: {sample['instruction']}")
        print(f"Output: {sample['output'][:100]}...")


def main():
    parser = argparse.ArgumentParser(description='将EGFR CSV数据转换为LLaMA-Factory格式')
    parser.add_argument('csv_file', type=str, help='输入CSV文件路径')
    parser.add_argument('--output', '-o', type=str, default='data/egfr_molecules.json',
                        help='输出JSON文件路径 (默认: data/egfr_molecules.json)')
    
    args = parser.parse_args()
    
    convert_csv_to_alpaca(args.csv_file, args.output)


if __name__ == '__main__':
    main()

