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
    """Classify potency based on IC50 value"""
    if ic50_nm < 0.01:
        return "highly potent"
    elif ic50_nm < 1:
        return "potent"
    elif ic50_nm < 100:
        return "moderately potent"
    else:
        return "weak"


def classify_mw(mw):
    """Classify molecular weight"""
    if mw < 300:
        return "low molecular weight"
    elif mw < 500:
        return "moderate molecular weight"
    else:
        return "high molecular weight"


def classify_logp(logp):
    """Classify lipophilicity based on LogP"""
    if logp < 1:
        return "hydrophilic"
    elif logp < 3:
        return "moderately lipophilic"
    else:
        return "highly lipophilic"


def classify_qed(qed):
    """Classify drug-likeness based on QED"""
    if qed >= 0.7:
        return "excellent drug-likeness"
    elif qed >= 0.5:
        return "good drug-likeness"
    elif qed >= 0.3:
        return "moderate drug-likeness"
    else:
        return "poor drug-likeness"


def classify_tpsa(tpsa):
    """Classify polar surface area"""
    if tpsa < 60:
        return "low polar surface area with high membrane permeability"
    elif tpsa < 140:
        return "moderate polar surface area with good oral absorption"
    else:
        return "high polar surface area"


def generate_instruction(row):
    """Generate diverse English instructions based on molecular properties"""
    potency = classify_potency(row['ic50_nM'])
    mw_desc = classify_mw(row['MW'])
    logp_desc = classify_logp(row['LogP'])
    qed_desc = classify_qed(row['QED'])
    tpsa_desc = classify_tpsa(row['TPSA'])
    
    # Diverse English instruction templates
    templates = [
        f"Design a {potency} EGFR inhibitor for non-small cell lung cancer treatment",
        f"Generate a {potency} EGFR-targeted small molecule with {qed_desc}",
        f"Provide an EGFR inhibitor molecule with {logp_desc} and {mw_desc}",
        f"Create a {potency} EGFR inhibitor for lung cancer therapy",
        f"Build an EGFR-targeted drug molecule with IC50 < {row['ic50_nM']:.2e} nM",
        f"Develop a {mw_desc} EGFR inhibitor with {tpsa_desc}",
        f"Synthesize a {potency} EGFR antagonist for NSCLC treatment with {qed_desc}",
        f"Propose an EGFR inhibitor with pIC50 > {row['pIC50']:.1f} and {logp_desc}",
        f"Generate a {potency} EGFR-targeted molecule with molecular weight around {row['MW']:.0f}",
        f"Design an EGFR inhibitor for lung cancer with {potency} activity and {tpsa_desc}",
        f"Create an EGFR-targeted therapeutic with {qed_desc} and {mw_desc}",
        f"Develop a {logp_desc} EGFR inhibitor with {potency} activity",
        f"Generate an EGFR antagonist for NSCLC with IC50 value of {row['ic50_nM']:.2e} nM",
        f"Design a {mw_desc} EGFR inhibitor with {logp_desc} properties",
        f"Provide a {potency} EGFR-targeted small molecule for lung cancer treatment",
        f"Synthesize an EGFR inhibitor with {tpsa_desc} and {qed_desc}",
        f"Build a {potency} EGFR antagonist with molecular weight {row['MW']:.0f} Da",
        f"Create an EGFR inhibitor with {logp_desc}, {mw_desc}, and {potency} activity",
        f"Develop an EGFR-targeted drug with {qed_desc} for NSCLC therapy",
        f"Generate a {potency} EGFR inhibitor with optimal {tpsa_desc}",
    ]
    
    return random.choice(templates)


def convert_csv_to_alpaca(csv_path, output_dir):
    """转换CSV数据为Alpaca格式的JSON，并切分为train/val/test"""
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
    
    print(f"\n总共转换: {len(alpaca_data)} 条样本")
    
    # 随机打乱数据
    random.shuffle(alpaca_data)
    
    # 按8:1:1切分数据集
    total_size = len(alpaca_data)
    train_size = int(total_size * 0.8)
    val_size = int(total_size * 0.1)
    
    train_data = alpaca_data[:train_size]
    val_data = alpaca_data[train_size:train_size + val_size]
    test_data = alpaca_data[train_size + val_size:]
    
    print(f"\n数据集切分:")
    print(f"  训练集: {len(train_data)} 条 ({len(train_data)/total_size*100:.1f}%)")
    print(f"  验证集: {len(val_data)} 条 ({len(val_data)/total_size*100:.1f}%)")
    print(f"  测试集: {len(test_data)} 条 ({len(test_data)/total_size*100:.1f}%)")
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存三个数据集
    datasets = {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }
    
    for split_name, split_data in datasets.items():
        output_path = output_dir / f"egfr_molecules_{split_name}.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
        print(f"  已保存: {output_path}")
    
    # 显示示例
    print("\n训练集前3个样本示例:")
    for i, sample in enumerate(train_data[:3], 1):
        print(f"\n样本 {i}:")
        print(f"Instruction: {sample['instruction']}")
        print(f"Output: {sample['output'][:100]}...")


def main():
    parser = argparse.ArgumentParser(description='将EGFR CSV数据转换为LLaMA-Factory格式并切分为train/val/test')
    parser.add_argument('csv_file', type=str, help='输入CSV文件路径')
    parser.add_argument('--output-dir', '-o', type=str, default='data',
                        help='输出目录 (默认: data)')
    
    args = parser.parse_args()
    
    convert_csv_to_alpaca(args.csv_file, args.output_dir)


if __name__ == '__main__':
    main()


