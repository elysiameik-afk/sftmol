# EGFR分子生成SFT快速开始

## 使用流程

### 1. 转换数据（8:1:1自动切分）
```bash
python scripts/convert_egfr_data.py your_egfr_data.csv
```

生成文件：
- `data/egfr_molecules_train.json`
- `data/egfr_molecules_val.json`
- `data/egfr_molecules_test.json`

### 2. 配置wandb
```bash
export WANDB_API_KEY=your_key
# 或
wandb login
```

### 3. 启动训练
```bash
bash train_egfr.sh
```

## 关键配置

| 参数 | 值 |
|------|-----|
| 模型 | Qwen3-0.6B-Instruct |
| LoRA | rank=16, alpha=32 |
| Batch | 8×4=32 (effective) |
| 学习率 | 5e-5 |
| Epochs | 5 |
| 显存 | ~20GB |

## 输出

模型：`saves/qwen3-0.6b/lora/egfr_sft/`  
日志：wandb面板

## 数据格式

**Input**: 基于分子属性的多样化指令  
**Output**: `<SMILES>分子结构</SMILES>`

指令示例：
- "设计一个强效的EGFR抑制剂用于非小细胞肺癌治疗"
- "生成一个中等分子量的EGFR靶点小分子药物"

