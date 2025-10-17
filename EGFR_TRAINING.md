# EGFR分子生成模型训练指南

## 快速开始

### 1. 数据转换
```bash
python scripts/convert_egfr_data.py your_egfr_data.csv
```
这会自动切分数据（8:1:1）并生成三个文件：
- `data/egfr_molecules_train.json` (80% 训练集)
- `data/egfr_molecules_val.json` (10% 验证集)
- `data/egfr_molecules_test.json` (10% 测试集)

### 2. 配置wandb（可选）
```bash
export WANDB_API_KEY=your_api_key
# 或
wandb login
```

### 3. 开始训练
```bash
bash train_egfr.sh
```

## 配置说明

**模型**: Qwen3-0.6B-Instruct  
**方法**: LoRA微调 (rank=16, alpha=32)  
**显存**: ~20GB (32GB足够)  
**训练时间**: 根据数据量而定

## 训练参数

- **Batch size**: 8 × 4 = 32 (effective)
- **学习率**: 5e-5
- **Epochs**: 5
- **数据切分**: 8:1:1 (train/val/test)

## 输出文件

训练完成后，模型保存在:
```
saves/qwen3-0.6b/lora/egfr_sft/
├── adapter_config.json
├── adapter_model.safetensors
├── training_args.bin
└── trainer_state.json
```

## 监控训练

查看wandb面板: https://wandb.ai/

## 推理示例

训练完成后，可以这样推理:
```bash
llamafactory-cli chat examples/inference/qwen3_egfr_sft.yaml
```

（需要先创建对应的推理配置文件）


