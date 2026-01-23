# IVT-LR 各潜在阶段输入向量形状

下面总结 `qwen_vl/qwen_ivtlr.py` 与 `chameleon/chameleon_ivtlr.py` 在训练阶段给底层 LLM 的输入张量形状。符号说明：

- **B**：batch size。
- **D**：隐藏维度（由基础 LLM embedding 大小决定）。
- **K**：每阶段选择并插入的视觉 patch 数（`num_selected_patches`，默认为 32）。
- **L0**：首个 `<|latent|>` 位置索引（0-based）。
- **N**：当前样本中的 latent token 总数。
- **end_t**：第 `t` 个潜在阶段（`t` 从 0 开始）前向时切片给 LLM 的有效序列长度。

## 长度递推

初始化 `end_0 = L0`，随后每完成一轮潜在阶段都会插入 1 个“潜在文本”占位和 K 个 Top-K 视觉 patch，因此：

- `end_{t+1} = end_t + (1 + K)`

即第 `t` 轮前向使用长度为 `end_t = L0 + t * (K + 1)` 的前缀序列。循环执行 `t = 0 .. N-1`。

## 传给 LLM 的主要张量形状

在第 `t` 个潜在阶段调用基础因果语言模型（`self.base_causallm`）时：

- `inputs_embeds`: `(B, end_t, D)`
- `attention_mask`: `(B, end_t)`
- `position_ids`: `(B, end_t)`
- `pixel_values`: `(B, 3, H, W)`（只在第一轮需要；后续使用 KV cache 时不重复送入）

每轮前向会输出 `hidden_states[-1]` 作为“潜在文本”填充值，并基于平均注意力选出 K 个视觉 patch 嵌入插入到序列末尾，形成下一轮的 `inputs_embeds` 长度 `end_{t+1}`。

### 潜在 token 与视觉插入的具体形状
- **潜在文本填充**：`hidden_states[-1]` 的形状为 `(B, end_t, D)`；每个样本只取与当前 `<|latent|>` 对齐的一行 `hidden_states[b, rel_pos, :]`，写回原位置后仍保持整体 `inputs_embeds` 形状 `(B, end_t, D)`。
- **选中视觉 patch**：`select_image_embeds` 在 Top-K 后堆叠为 `(B, K, D)`，随后与当前前缀拼接，得到下一轮的 `inputs_embeds` 形状 `(B, end_t + K, D)`，对应的 `attention_mask`/`position_ids`/`image_mask` 也同步延长到长度 `end_t + K`。
- **阶段切片长度**：完成插入后，下一轮的有效前缀长度更新为 `end_{t+1} = end_t + (1 + K)`，其中额外的 1 来自对 `<|latent|>` 位置的监督（labels 解冻）。

### 视觉 patch 的 Top-K 选择细节
- **平均注意力来源**：`self.base_causallm` 在当前阶段返回的 `attentions` 为逐层、逐头的注意力矩阵，形状 `(num_layers, B, num_heads, end_t, end_t)`；代码将所有层在 head 维拼接后对 head 取均值，得到 `avg_attn (B, end_t, end_t)`。
- **取当前 token 的注意力行**：对每个 batch 取序列末尾位置 `end_t-1` 的注意力分布（形状 `(end_t,)`），表示当前 latent token 对历史 token 的关注度。
- **约束候选范围**：`image_mask` 记录 `<|visual_start|>...<|visual_end|>` 区间及未被选中过的 image token 位置；非候选位置打上 `-inf`，保证 Top-K 只在剩余可用的视觉 patch 内选择。
- **为何只能选未被使用的 patch**：每轮选择后，代码会把已插入的 patch 在 `image_mask` 中标记为 False，下一轮的 Top-K 计算会将这些位置掩蔽为 `-inf`。这样可以避免同一视觉 token 被重复引用，确保每个阶段能引入新的视觉细节（“贪心覆盖”更多 patch），同时也防止重复 token 的梯度在多轮中被过度放大，保持训练稳定。
- **相对索引转绝对索引**：在可用区间中截取 `[vs+1:ve]`（视觉 token 段，去掉起止标记），对该段做 `topk(K)` 得到相对位置，再加上 `vs+1` 转成原序列的绝对位置。
- **序列插入与屏蔽**：把对应 `inputs_embeds[b, abs_idxs, :] (K, D)` 取出，插入当前序列末尾；同时将这些位置在 `image_mask` 中标记为 False，避免后续阶段重复选中。

## 最终阶段

完成 N 轮潜在循环后，代码再用长度 `end_N = L0 + N * (K + 1)` 的序列做一次前向，拼接所有阶段的 logits，得到：

- `logits`: `(B, end_N, V)`，其中 V 为词表大小。

上述形状同时适用于 Qwen2-VL 与 Chameleon 分支，区别仅在于底层视觉编码器输出维度（体现在 D 的取值上）。
