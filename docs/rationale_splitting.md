# 显式 CoT 数据集中 rationale 的切分示例

IVT-LR 的两个训练入口在加载数据集时都会对 `rationale` 文本做相同的预处理：

1. 去掉换行符，得到一行的解释文本。
2. 按句号+空格（`. `）切分为步骤列表，并清理末尾空字符串。
3. 如果步骤数超过 3，则按总长度尽量均分为 3 段（余数从前往后分配），再用 `. ` 拼回字符串。

对应代码位置：
- Qwen-VL 路线：`qwen_vl/qwenvl_run.py` 的 `process_example`。 
- Chameleon 路线：`chameleon/chameleon_run_sqa.py` 的 `process_example`。

## 示例
下面用一个包含 7 句话的 rationale 展示切分结果：

```
原始 rationale：
Sentence A. Sentence B. Sentence C. Sentence D. Sentence E. Sentence F. Sentence G.
```

1. 去除换行和多余空格后，按 `. ` 切分得到 7 条步骤：
   - A, B, C, D, E, F, G
2. 因为步骤数大于 3，计算平均步长：`step_size = 7 // 3 = 2`，余数 `remainder = 7 % 3 = 1`。
3. 从前往后分配余数，把 7 条步骤重新合并为 3 段：
   - 第 1 段包含 `step_size + 1 = 3` 条（余数用于第一段）：`A. B. C`
   - 第 2 段包含 2 条：`D. E`
   - 第 3 段包含 2 条：`F. G`

训练时，这 3 段会按阶段依次喂给模型，示例格式如下：

```
steps[0] = "A. B. C"
steps[1] = "D. E"
steps[2] = "F. G"
```

这样能在最多 3 个阶段内覆盖原始 rationale 的完整语义，又避免过长的阶段序列。
