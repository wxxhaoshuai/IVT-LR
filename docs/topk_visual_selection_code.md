# Top-K 视觉 token 选取代码片段

下列片段摘自两条实现（Qwen-VL 与 Chameleon）的 `forward`，展示如何从最后一步注意力中选出未被使用过的 K 个视觉 patch：

## Qwen-VL 版（`qwen_vl/qwen_ivtlr.py`）

平均注意力的计算方法：模型在每一层都会返回形如 `(B, n_heads, seq_len, seq_len)` 的注意力矩阵列表 `attentions`，其中 `attentions[l][:, h, i, j]` 表示第 `l` 层第 `h` 个头在查询位置 `i` 上对键位置 `j` 的权重。代码先沿着头维拼接所有层的注意力 `torch.cat(attentions, dim=1)`，得到 `(B, L·H, seq_len, seq_len)`，再在所有层和头上取均值 `mean(dim=1)`，得到单个平均矩阵 `(B, seq_len, seq_len)`，用于后续 Top-K 评分。最后只取当前阶段最后一个 token（索引 `end-1`）对应的行，作为本阶段视觉 patch 的相关性分数。
```python
# 平均所有层与头后得到 (B, seq_len, seq_len)
avg_attn = torch.cat(attentions, dim=1).mean(dim=1)
current_seq_len = avg_attn.size(1)
select_image_embeds = []

for b in range(B):
    last_attn = avg_attn[b, end - 1]           # 当前阶段最后一个 token 的注意力
    vs, ve = vs_pos_per_batch[b], ve_pos_per_batch[b]
    scores = last_attn.clone()
    allowed_positions = image_mask[b, :current_seq_len]
    scores[~allowed_positions] = float("-inf")  # 已选过的 patch 置 -inf，防止重复

    rel_scores = scores[vs + 1 : ve]
    topk_rel = rel_scores.topk(self.num_selected_patches, sorted=False)[1]
    abs_idxs = (vs + 1) + topk_rel
    image_mask[b, abs_idxs] = False             # 标记这些 patch 已被使用
    picked = inputs_embeds[b, abs_idxs, :]
    select_image_embeds.append(picked)

select_image_embeds = torch.stack(select_image_embeds, dim=0)
```

## Chameleon 版（`chameleon/chameleon_ivtlr.py`）
```python
avg_attn = torch.cat(attentions, dim=1).mean(dim=1)
current_seq_len = avg_attn.size(1)
select_image_embeds = []

for b in range(B):
    last_attn = avg_attn[b, end - 1]
    vs, ve = img_starts[b], img_starts[b] + 1024  # Chameleon 每张图固定 1024 patch
    scores = last_attn.clone()
    allowed_positions = image_mask[b, :current_seq_len]
    scores[~allowed_positions] = float("-inf")

    rel_scores = scores[vs: ve]
    topk_rel = rel_scores.topk(self.num_selected_patches, sorted=False)[1]
    abs_idxs = vs + topk_rel
    image_mask[b, abs_idxs] = False
    picked = inputs_embeds[b, abs_idxs, :]
    select_image_embeds.append(picked)

select_image_embeds = torch.stack(select_image_embeds, dim=0)
```

> 两个版本的主要差异是视觉区间的起止（Qwen-VL 使用 `<|visual_start|>` 与 `<|visual_end|>` 边界，Chameleon 固定 1024 patch），其余逻辑均一致：基于平均注意力选分数、用 `image_mask` 屏蔽已选 patch，得到本阶段插入的视觉 token 嵌入。
