# 数据集读取路径说明

本库的训练与推理脚本都通过 🤗 `datasets.load_dataset` 直接拉取公开数据集；如需改成本地路径，可将 `load_dataset` 的第一个参数替换为本地目录或自定义数据集名称。

## Qwen2-VL 训练与推理
- **训练入口 `qwen_vl/qwenvl_run.py`**：默认从 Hugging Face Hub 读取 `LightChen2333/M3CoT`，随后做 rationale 预处理与步骤划分。【F:qwen_vl/qwenvl_run.py†L168-L202】
- **推理脚本 `qwen_vl/infer.py`**：同样调用 `load_dataset("LightChen2333/M3CoT")`，并过滤有图像的测试集样本。【F:qwen_vl/infer.py†L115-L136】

## Chameleon 训练与推理
- **训练入口 `chameleon/chameleon_run_sqa.py`**：使用 `load_dataset("derek-thomas/ScienceQA")` 获取 ScienceQA，并在本地脚本中合并 lecture/solution 为 rationale。【F:chameleon/chameleon_run_sqa.py†L163-L193】
- **推理脚本 `chameleon/infer_chameleon_scienceqa.py`**：同样从 `derek-thomas/ScienceQA` 读取测试集，再筛选包含图像的样本供生成评测。【F:chameleon/infer_chameleon_scienceqa.py†L135-L152】

> 如果需要指定本地数据路径，可将上述 `load_dataset` 第一个参数换成本地目录，例如 `load_dataset("path/to/local/data")`，其余管线逻辑保持不变。
