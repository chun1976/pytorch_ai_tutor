# Step 17 的推理代码不修改 step12/model.py

Step 17 需要带 KV cache 的增量前向，而 Step 12 的 `GPT.forward` 是全量前向。我们在 `step17/` 里
另写一份带 cache 的 decoder（用 `state_dict` 加载 Step 12 权重做等价性对照），而不是给
`step12/model.py` 加 `use_cache` 分支。

理由：Step 12 的 forward 是 77 个已通过测试依赖的参考实现，也是 Step 13/14 的对齐基线；在里面加
条件分支会让"参考实现"随 Step 17 的调度需求漂移，且 cache 的正确性验证会变成自证。代价是两份
attention 代码，靠测试里的 `max|Δlogits| < 1e-4` 约束二者不许分叉。

同样的取舍也适用于 continuous batching 的 padding 拼接：它是 Step 17 的调度关注点，不回流到 Step 12。
