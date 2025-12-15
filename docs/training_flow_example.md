# Qwen2-VL 训练流程示例（含数据走查）

本文用一份玩具样本串联起 `qwen_vl/qwenvl_run.py` 的数据处理、分阶段拼接和批处理逻辑，方便新人对照代码理解每一步的输入输出。

## 端到端流程
1) **加载与规范化原始样本**：通过 `datasets.load_dataset` 读取 M3CoT 拆分。每条样本包含 `image`、`question`、`choices`、`rationale`、`answer` 等字段。
2) **rationale 切分**：`process_example` 去掉换行后用 `. ` 切成步骤，清理空尾；若超过 3 句则按总步数均分成最多 3 段，得到可复用的 `steps` 列表。 【F:qwen_vl/qwenvl_run.py†L78-L114】
3) **提示模板**：问题与选项被格式化为带 `Answer:` 前缀的提示串，再与图片一起组织成单轮对话，交给 `AutoProcessor.apply_chat_template`、`process_vision_info`、`processor(...)` 得到 `input_ids`、`image_grid_thw`、`pixel_values`，这些字段会存回数据集供后续复用。 【F:qwen_vl/qwenvl_run.py†L116-L164】
4) **文本字段分词**：`get_dataset` 将存好的列表转为 token：问题模板（`question_tokenized`）、每个 rationale 片段（`steps_tokenized`），以及答案后缀 `Therefore, the answer is <answer><eos>`。若总体长度超出 3400 的保护上限，会砍掉靠后的 rationale 片段。 【F:qwen_vl/dataset.py†L21-L63】
5) **按 epoch 组装潜在序列**：每个 epoch 计算 `scheduled_stage = min(max_latent_stage, epoch // epochs_per_stage + 1)`，交给 `get_cot_latent_dataset` 拼接 `[question_tokenized] + <|latent|>*N + 剩余 rationale + answer`。其中 `N` 等于 `scheduled_stage`，首个阶段就会插入 1 个 latent；跳过的 rationale 片段数为 `max(scheduled_stage-1, 0)`，标签在题干与潜在占位符上全部置 `-100`，只监督被保留的 rationale 和答案。 【F:qwen_vl/qwenvl_run.py†L200-L231】【F:qwen_vl/dataset.py†L97-L165】
6) **批量整理与对齐**：`MyCollator` 右侧 padding，对齐所有样本的首个 latent 位置以生成 `position_ids`，并把 labels 的 padding 也置为 `-100`，最终返回 `input_ids`、`labels`、`attention_mask`、`position_ids`、`pixel_values`、`image_grid_thw`。 【F:qwen_vl/dataset.py†L65-L95】【F:qwen_vl/dataset.py†L167-L205】
7) **训练步**：DeepSpeed 引擎调用 `IVTLR` 包装模型，在每个潜在阶段插入视觉 patch 与“潜在文本”再送入底层 Qwen2-VL，累计 logits 计算损失并反向传播，可选用 W&B 记录。外层 DataLoader 迭代发生在 `for step, batch in enumerate(train_dataloader)`，每个 batch 仅调用一次 `outputs = model_engine(**batch)` 并取其中的 `loss`。 【F:qwen_vl/qwenvl_run.py†L172-L337】

## 单个 batch 的代码跳转路径（Qwen2-VL）

下面按一次 DataLoader 迭代梳理“数据 → 模型 → loss”的跳转：

1. **Dataset → DataLoader**：`get_cot_latent_dataset` 依据 `scheduled_stage` 动态插入 `<|latent|>` 占位并生成 `input_ids`/`labels` 等字段，返回的 `dataset_train` 被 DataLoader 包上一层 `DistributedSampler` 和 `MyCollator`。 【F:qwen_vl/qwenvl_run.py†L266-L289】【F:qwen_vl/dataset.py†L201-L279】
2. **Collator padding 与对齐**：`MyCollator.__call__` 先看 batch 中最靠右的首个 latent，把其他样本在左侧补齐以对齐潜在位置，然后调用 `pad_without_fast_tokenizer_warning` 右侧补齐长度，最终输出张量化的 `input_ids`、`labels`、`attention_mask`、`position_ids`、`pixel_values`、`image_grid_thw`。 【F:qwen_vl/dataset.py†L106-L200】
3. **送入设备并调用 DeepSpeed Engine**：训练循环把 batch 中除 `idx` 之外的张量移到当前 rank，然后直接调用 `outputs = model_engine(**batch)`；`model_engine` 是 `deepspeed.initialize` 返回的包装器，会转到内部的 `IVTLR.forward`。 【F:qwen_vl/qwenvl_run.py†L159-L329】
4. **IVTLR 前向的多阶段展开**：`IVTLR.forward` 先用视觉编码器替换 `<|image_pad|>` 位置的嵌入、构建 `image_mask`，再按 latent 数量循环：每轮截取当前前缀送入底层 Qwen2-VL，取出 logits、hidden_states 和平均注意力，基于注意力挑选未用过的视觉 token（Top-K），把对应隐藏状态/视觉 patch 插回 `inputs_embeds` 并更新 `attention_mask`/`position_ids` 等，然后推进 `end` 游标进入下一轮。每轮 logits 推入 `all_logits`。 【F:qwen_vl/qwen_ivtlr.py†L83-L290】
5. **拼接 logits 与计算单个 loss**：循环结束后将 `all_logits` 拼为 `(B, final_S, V)` 的整体 logits，用 `new_labels` 在尾部对齐原始监督区间，右移一位后用 `CrossEntropyLoss(ignore_index=-100)` 计算单标量 `loss`，并返回给 DeepSpeed Engine。外部训练循环每个 batch 只看到这一份聚合后的 `loss`。 【F:qwen_vl/qwen_ivtlr.py†L303-L316】【F:qwen_vl/qwenvl_run.py†L326-L337】


## 玩具样本示例
设原始字段为：
- `question`: "Why do shadows look longer at sunset?"
- `choices`: ["The Sun is higher", "Light comes at a low angle", "Clouds stretch shadows", "The ground is warmer"]
- `rationale`: "The Sun is lower in the sky. Light hits at a shallow angle. Objects block light over more ground. Longer ground coverage makes shadows longer."（四句话）
- `answer`: `B`

预处理后的要点：
- **rationale 分段** → 按 `. ` 切为 4 步，再均分回 3 段：`["The Sun is lower in the sky.", "Light hits at a shallow angle.", "Objects block light over more ground. Longer ground coverage makes shadows longer."]`。
- **提示模板** →
  ```
  [Question]:{Why do shadows look longer at sunset?}
  [Options]:
  (A){The Sun is higher}
  (B){Light comes at a low angle}
  (C){Clouds stretch shadows}
  (D){The ground is warmer}
  Answer:
  ```
  该模板与图片组成单轮对话后再分词。

为了突出“阶段递减”的真实逻辑，下例假设 `epochs_per_stage = 1`、`max_latent_stage ≥ 3`。记
- `Q` 表示 `question_tokenized` 的整段 token 序列；
- `S0`、`S1`、`S2` 表示三个 rationale 片段的 token 序列；
- `A` 表示 `answer_tokenized`（含结尾 `<eos>`）。

三个阶段对应的拼接与监督如下（`<L>` 代表 `<|latent|>` 的单个 token）：
- **第 1 阶段（scheduled_stage=1）**：直接在题干后放 1 个 latent，保留全部 rationale。
  - `input_ids`: `Q + <L> + S0 + S1 + S2 + A`
  - `labels`: `[-100] * (len(Q) + 1) + S0 + S1 + S2 + A`（题干与 latent 被屏蔽）

- **第 2 阶段（scheduled_stage=2）**：跳过首段 rationale，并在原位置放 2 个 latent。
  - `input_ids`: `Q + <L> + <L> + S1 + S2 + A`
  - `labels`: `[-100] * (len(Q) + 2) + S1 + S2 + A`

- **第 3 阶段（scheduled_stage=3）**：跳过前两段 rationale，放 3 个 latent。
  - `input_ids`: `Q + <L> + <L> + <L> + S2 + A`
  - `labels`: `[-100] * (len(Q) + 3) + S2 + A`

若继续升到第 3 阶段，所有 rationale 都被跳过，只剩 `Q + <L>*3 + A`，监督区间仅覆盖答案。`MyCollator` 会将 `position_ids` 对齐到每个批次首个 latent 的位置，保证不同阶段的样本仍能组成同一 batch。 【F:qwen_vl/dataset.py†L65-L95】【F:qwen_vl/dataset.py†L97-L205】

### 在示例中 loss 如何计算（代码对应 `qwen_ivtlr.py` 末尾）
1) **阶段 logits 拼接**：每轮潜在阶段得到的 `outputs.logits` 会被压入 `all_logits`，最后用 `torch.cat(all_logits, dim=-2)` 得到形状 `(B, final_S, V)` 的整体 logits，其中 `final_S` 比原始 `input_ids` 更长，因为包含插入的 latent 文本向量与 Top-K 视觉 patch。 【F:qwen_vl/qwen_ivtlr.py†L288-L307】
2) **对齐标签尾部**：构造 `new_labels`（形状 `(B, final_S)`），全部置 `-100` 后，把原始 `labels` 贴到右侧 `num_labels` 个位置。这样不管序列在前方增加了多少 latent/视觉 token，真正监督的位置始终是最右侧的有效文本。 【F:qwen_vl/qwen_ivtlr.py†L309-L312】
3) **右移并求交叉熵**：把 logits 和标签各右移一位（`shift_logits = logits[..., :-1, :]`、`shift_labels = new_labels[..., 1:]`），再用 `CrossEntropyLoss(ignore_index=-100)` 计算 token-level 损失。被标记为 `-100` 的题干和 latent 占位符不会贡献梯度。 【F:qwen_vl/qwen_ivtlr.py†L312-L314】
4) **示例对齐方式**：以“第 2 阶段”样本为例，`input_ids = Q + <L> + <L> + S2 + A`，经过 IVTLR 插入两个 latent hidden states 与 K 个视觉 patch 后，`final_S` 约等于 `|Q| + 2 + |S2| + |A| + 2 + 2K`。`new_labels` 的后 `|S2|+|A|+2` 个位置填入原 `labels`（含开头的两个 `-100`），其它前缀全部是 `-100`。因此只有 `S2 + A` 的 token 参与损失，和“监督区间收缩”逻辑一致。

## 训练时的模型输出（Qwen2-VL 示例）
- **调用与字段**：训练循环中对 `model_engine(**batch)` 的调用返回 `Outputs(loss, inputs_embeds, logits)`，随后取 `loss` 进行反向传播和日志打印。外层只拿到这一个标量，内部多阶段细节都已在 `IVTLR.forward` 展开。 【F:qwen_vl/qwenvl_run.py†L321-L337】
- **内部多阶段如何展开**：`IVTLR.forward` 先找出 `<|latent|>` 的数量 `max_n_latents`，按 `for pass_idx in range(max_n_latents)` 循环。每轮会：
  - 用当前前缀调用底层模型拿到 `logits_this`、最终一层 `hidden_states` 和跨层平均注意力 `avg_attn`；
  - 根据 `avg_attn` 选出 Top-K 新视觉 patch，把上轮的 latent 位置替换为对应的隐藏状态，并把 latent 与视觉 patch 插回序列；
  - 更新游标 `end = end + 1 + K` 后进入下一轮。
  每轮的 `logits_this` 会被压入 `all_logits`，循环结束后再 `torch.cat` 成一次性返回的 `logits`。 【F:qwen_vl/qwen_ivtlr.py†L104-L207】【F:qwen_vl/qwen_ivtlr.py†L289-L304】
- **`logits` 含义**：`IVTLR.forward` 会把每个潜在阶段的模型输出按序拼在一起，形成形状 `(batch_size, 扩展后序列长度, vocab_size)` 的 `logits`。扩展后的序列长度包含了已插入的潜在文本与 Top-K 视觉 patch，因此比原始 `input_ids` 更长。 【F:qwen_vl/qwenvl_run.py†L303-L327】【F:qwen_vl/qwen_ivtlr.py†L303-L314】
- **`loss` 计算**：先在尾部对齐原始 `labels`，再对 `logits` 右移一位做 token-level 交叉熵，`ignore_index=-100` 确保题干和 latent 占位符不计入损失。外部训练循环每个 batch 只看到这一份聚合后的 `loss`，不会额外拆成多阶段子损失。这个 `loss` 反映当前阶段保留的 rationale+答案与模型预测的匹配程度，是训练过程中打印和上报 W&B 的指标。 【F:qwen_vl/qwen_ivtlr.py†L307-L315】【F:qwen_vl/qwenvl_run.py†L326-L337】

### 为什么默认脚本看起来“只跑了一次”
- **每个 epoch 的 latent 个数是调度出来的**：`scheduled_stage = min(max_latent_stage, epoch // epochs_per_stage + 1)`，在默认配置下 `epochs_per_stage=4`，因此第 0～3 个 epoch 的 `scheduled_stage` 都是 1，对应的数据集中仅插入 1 个 `<|latent|>`。`IVTLR.forward` 会按 `max_n_latents` 循环，这种情况下只进入一次循环，看上去像“没有多阶段”。【F:qwen_vl/qwenvl_run.py†L266-L277】【F:qwen_vl/qwen_ivtlr.py†L132-L221】
- **提升到第 2 阶段才会多次推理**：当训练进入第 4 个 epoch（`scheduled_stage=2`）及以后，`get_cot_latent_dataset` 会在题干后插入 2 个 latent 并跳过首段 rationale，此时 `forward` 的 `for pass_idx in range(max_n_latents)` 会迭代两轮，依次插入 latent hidden state 与 Top-K 视觉 patch；阶段 3 同理会迭代三轮。要想一开始就看到多次推理，可以把 `epochs_per_stage` 调小或直接在配置里设置更大的 `resume` 起始轮数。【F:qwen_vl/dataset.py†L97-L165】【F:qwen_vl/qwen_ivtlr.py†L104-L221】

## 训练时的控制台日志含义（Qwen2-VL 示例）
- **启动提示**：`Initializing DeepSpeed Training!`、`line 57`、`start loading model` 依次表明脚本已进入主函数、完成分布式初始化并开始加载 Qwen2-VL 权重与 tokenizer。`latent_id: ...` 打印 tokenizer 为 `<|latent|>` 分配的 token id，方便核对自定义标记是否正确注册。对应代码在 `main()` 初始化阶段。 【F:qwen_vl/qwenvl_run.py†L65-L151】
- **资源与模式确认**：`Running Deepspeed on rank = {rank}, world size = {world_size}` 表示当前进程的分布式 rank 与总卡数；若配置了 BF16，会在这之后把模型权重切换到 bfloat16。 【F:qwen_vl/qwenvl_run.py†L152-L159】
- **训练迭代内的跟踪（逐行对应代码）**：
  - `print("start")`（第 299 行）在每个 `for step, batch in enumerate(train_dataloader)` 开头标记一次微批的开始；首步若启用 W&B，还会打印 `logging training data` 并把 `input_ids`/`labels` 转成文本写入表格，方便回溯样本。 【F:qwen_vl/qwenvl_run.py†L299-L320】
  - `outputs = model_engine(**batch)` 与 `loss = outputs.loss` 产生 token-level 交叉熵；随后 `print(f"loss: {loss}")`（第 327 行）直接把张量格式的损失输出。 【F:qwen_vl/qwenvl_run.py†L321-L329】
  - 梯度回传与优化由 `model_engine.backward(loss)`、`model_engine.step()`（第 329-330 行）完成；之后的 `pbar.set_description(...)` 组装了 `Training Epoch: {epoch+1}/{configs.num_epochs}, batch {step}/{len(train_dataloader)} completed (loss: ...)` 这样的字符串写进 tqdm 描述，但因为循环里没有调用 `pbar.update()`，进度条主体始终显示 `0/total`。 【F:qwen_vl/qwenvl_run.py†L331-L344】
  - `print("finish")`（第 345 行）表示该微批的前向、反向和日志描述全部结束。若设置了 `gradient_accumulation_steps>1`，这些打印仍按微批出现，但优化器只在累积满 N 个微批后才真正更新权重。 【F:qwen_vl/qwenvl_run.py†L292-L345】
- **断点与保存**：每训练 4 个 epoch，会在 rank 0 上打印 `Epoch {epoch+1} FP32 save to <path>`，表示从 ZeRO-3 检查点恢复出的全精度权重已保存到磁盘，随后临时目录会被清理以释放空间。 【F:qwen_vl/qwenvl_run.py†L349-L375】

### 示例串的拆解与含义
假设日志中出现：
```
Training Epoch: 1/1, batch 73/983 completed (loss: 1.4609:   0%|          | 0/122 [01:06<?, ?it/s]
Training Epoch: 1/1, batch 73/983 completed (loss: 1.1797:   0%|          | 0/122 [01:06<?, ?it/s]
start
finish
start
loss: 1.796875
loss: 1.2578125
loss: 0.8515625
loss: 0.79296875
finish
```
可以按以下方式解读：
- 以 `Training Epoch: ... batch 73/983 completed (loss: ...)` 开头的字符串来自 `pbar.set_description`（第 341-344 行）；`73/983` 是当前微批索引与 DataLoader 总长度（未计梯度累积）。后缀的 `0%|...| 0/122` 来自 `tqdm(total=total_length)`，其中 `total_length = len(train_dataloader) // configs.gradient_accumulation_steps`（第 283-287 行）；默认 `len(train_dataloader)=983`、`gradient_accumulation_steps=8`，因此总步数为 `983 // 8 = 122`。由于循环内没有 `pbar.update()`，进度条主体始终停在 `0/122`。 【F:qwen_vl/qwenvl_run.py†L283-L345】
- `start` / `finish` 对应第 299 行与第 345 行的打印，包裹了单个微批的完整生命周期。居中的多行 `loss: ...` 则来自第 327 行的 `print(f"loss: {loss}")`，是反向传播前的原始交叉熵标量。由于 tqdm 在行首插入回车符，这些输出导出后可能顺序交错或重复，是预期现象。 【F:qwen_vl/qwenvl_run.py†L299-L345】

