# torch-ai-tutor

一门从零到中级 AI 工程师的 PyTorch/LLM 课程仓库。每个 step 目录是一个可独立运行的章节，
章节之间靠"复用上一步训练出的 checkpoint"衔接，而不是靠共享代码库。

## Language

**step**：
一个自包含的课程章节目录（`stepNN/`），有自己的代码、教程、测试和结果文件。
_Avoid_: 模块、lesson、chapter

**checkpoint 约定**：
`latest.pt` 每轮覆盖，`best.pt` 仅在校验指标改善时覆盖；统一为
`{'epoch'|'step', 'model', 'optimizer', 'config'}` 字典。
_Avoid_: 权重文件、模型文件

**PPL（困惑度）**：
每 token 平均负对数似然的指数。跨分词器不可比，char-level 与 BPE 之间必须换算成 BPC 再比较。
_Avoid_: loss、perplexity 值

**completion-only PPL**：
只在 completion 区间计 loss 的 PPL（mask 掉 prompt 与 padding）。Step 16 起统一采用此口径。
_Avoid_: 评测 PPL、SFT PPL

**BPC（bits per character）**：
`PPL` 按每 token 字符数折算后的比特数，用于跨分词器比较。
_Avoid_: bits-per-byte

**历史基线**：
Step 12/15 在旧口径（含 prompt、旧数据）下记录的 PPL，只作参考保留，不与新口径并列排名。
（例外：`step12/checkpoints/ctx320` 是 40 步短训的**测量专用** checkpoint，质量不可用，不属于任何基线。）
_Avoid_: 旧结果、过期指标

---

## Step 17 推理与服务

**KV cache**：
每层保存已计算过的 K/V，使解码每步只前向一个新 token，代价是显存随序列线性增长。
_Avoid_: 注意力缓存、memo

**prefill / decode**：
prefill 一次前向整段 prompt 并填充 cache；decode 每步只喂一个新 token。
_Avoid_: 编码阶段、生成阶段

**TTFT（time to first token）**：
从请求到第一个生成 token 的耗时，主要由 prefill 决定。
_Avoid_: 首字延迟、latency

**GQA / MQA / MHA**：
K/V 头数分别为 `n_heads/group`、1、`n_heads` 的注意力变体；决定 KV cache 大小与访存带宽。
_Avoid_: 多头优化、共享头

**paged KV**：
把 KV cache 切成固定大小 block，用 `block_table` 间接寻址，从而消除连续显存预分配带来的碎片。
_Avoid_: 分块缓存、KV 分页池

**continuous batching**：
以"一步"为调度单位，请求完成即退出 batch、新请求随时加入，而不是等整个 batch 全部生成完。
_Avoid_: 动态 batch、流式 batch

**投机解码（speculative decoding）**：
draft 模型先连续猜 k 个 token，target 模型一次前向并行验证，按最长匹配前缀接受；
接受率为接受 token 数 / 提出 token 数。
_Avoid_: 草稿解码、预测解码

---

## Step 18 MoE

**专家（expert）**：
MoE 层里并列的 FFN 之一；每个 token 只走其中 top-k 个，未被选中的专家不参与该 token 的计算。
_Avoid_: 分支、子网络

**路由（router / gate）**：
把 token 隐状态映射成 E 个专家分数的线性层；分数决定 top-k 选择，也进入负载均衡损失。
_Avoid_: 门控网络、调度器

**capacity factor**：
每个专家可接纳 token 数的上界系数：`capacity = ceil(factor · tokens · k / E)`；超出部分被丢弃。
_Avoid_: 容量上限、buffer

**token dropping**：
因超出 capacity 而得不到任何专家贡献的 token；它仍保留残差连接，但 MoE 分支输出为零。
_Avoid_: 丢包、溢出

**负载均衡损失（aux loss）**：
`E · Σ f_i · P_i`，均匀路由时等于 1、坍缩到单一专家时趋近 E；用梯度把路由推回均匀。
_Avoid_: 均衡正则、惩罚项

**激活参数（activated params）**：
单个 token 实际参与计算的参数量。MoE 对比 dense 必须对齐这个数，而不是总参数量。
_Avoid_: 有效参数、稀疏参数

**专家偏置（expert bias）**：
只加到路由"选择分数"上的可学习/统计偏置，按各专家负载增减，用来在不污染主损失的前提下保持均衡。
_Avoid_: 路由偏置、负载偏置

**数据受限 / 容量受限**：
数据受限指唯一 token 相对于参数太少（远低于每参数 20 token），此时增加容量只会加剧过拟合；
容量受限指数据足够而模型欠拟合。判断 MoE 是否有意义之前，必须先分清处于哪一档。
_Avoid_: 小模型、欠拟合

**路由熵（routing entropy）**：
单个 token 的 gate 分布在专家上的熵；均匀时等于 `ln E`。用 `entropy / ln E` 衡量路由是否接近"瞎猜"。
_Avoid_: 路由置信度、分布散度

**专家冗余度（expert redundancy）**：
同一批输入下，各专家输出的两两余弦相似度均值。趋近 1 说明专家是复制品，MoE 只是在做昂贵平均。
_Avoid_: 专家相似性、重复专家

**tokens/param（每参数 token 数）**：
训练时每个参数平均分到的 token 数，用来判断处于数据受限还是容量受限档位；经验最优约 20。
_Avoid_: 数据比例、训练轮数

**MDE（最小可检测效应）**：
在给定噪声 σ 与样本量 n 下，统计上能分辨的最小差异（`≈1.96·σ/√n`）。低于 MDE 的结论只能写"未检出"。
_Avoid_: 灵敏度、误差范围

---

## Step 19 长上下文

**位置外推（position extrapolation）**：
在短上下文上训练、到更长上下文上推理；"训练窗口"是分界线，超过它 RoPE 的相位就进入未见区间。
_Avoid_: 长度泛化、上下文放大

**PI（位置插值）**：
把所有位置线性压缩 `p → p/s`，使 2k 的位置落回训练过的相位范围；等价于频率整体除以 s。
_Avoid_: 线性插值、位置缩放

**NTK-aware 缩放**：
按维度修改 RoPE 底数 `base' = base·s^(d/(d-2))`，高频维度几乎不变、低频维度大幅拉伸。
_Avoid_: NTK 插值、频率修正

**YaRN**：
在 NTK 基础上按波长分段（高频保持、低频插值、中间带线性过渡），并加一个注意力温度项。
本仓库实现的是简化版，去掉了 ramp 细节。
_Avoid_: YaRN 算法、长上下文微调

**needle-in-a-haystack**：
在长序列中埋一个 key-value，要求模型在末尾复述 value；按埋入深度统计准确率，用来测"位置能否被访问"。
_Avoid_: 检索测试、长文问答

**外推因子（factor）**：
目标长度与训练窗口之比（本章 2048/512 = 4）。PI/NTK/YaRN 的强度都由它决定。
_Avoid_: 缩放系数、倍数

---

## Step 20 多模态

**共享嵌入空间**：
图像与文本各自编码后落在同一个 L2 归一化的向量空间里；相似度用点积，相关对靠近、无关对远离。
_Avoid_: 联合空间、对齐层

**InfoNCE**：
batch 内的对比损失：对角线是正样本，其余 B²−B 个是负样本；对称版同时做 image→text 与 text→image。
_Avoid_: 对比损失、softmax 损失

**温度（logit scale）**：
`logits = τ · Î T̂ᵀ` 中的 τ，可学习；τ 大则负样本几乎不起作用，τ 小则训练只盯最难负样本。
_Avoid_: 缩放系数、sharpness

**投影层**：
把各模态编码器的输出映射到同一维度的线性层；作用是对齐度量空间，不是升维。
_Avoid_: adapter、对齐头

**图像条件生成（captioning）**：
以图像嵌入作为 prefix，条件化一个因果语言解码器；训练用 teacher forcing，推理用贪心/采样。
_Avoid_: 图生文、多模态生成

**exact-match caption**：
生成的整句与参考句完全一致才算对；对模板任务敏感，模板不唯一时该指标会被人为压低。
_Avoid_: 句子准确率、BLEU

---

## Step 21 RAG

**chunk（切分块）**：
检索的最小单位；本章用 span 表示，保证每个字符都属于且只属于一个连续区间（允许显式 overlap）。
_Avoid_: 片段、段落

**span 级切分**：
先确定边界再取子串，用"首尾对齐 + 相邻块无缝"三条不变量证明覆盖，而不是事后检查字符串。
_Avoid_: 窗口切分、定长切分

**BM25**：
词频饱和（k1）+ 文档长度归一（b）的稀疏检索打分；中文用字 + 字 bigram 代替分词器。
_Avoid_: 关键词检索、TF-IDF

**RRF（Reciprocal Rank Fusion）**：
用排名而不是分数融合多路召回：`Σ w/(k+rank)`；权重需要按单路质量调，等权通常不是最优。
_Avoid_: 分数融合、加权求和

**MMR**：
在相关性与已选结果的相似度之间取折中，用来抑制 top-k 里的同段重复。
_Avoid_: 去重、多样性重排

**拒答（abstention）**：
证据不足以回答时输出固定拒答语；本章用词面支持度而不是向量分数，因为分数在不同问题间不可分。
_Avoid_: 兜底、unknown

**增量索引**：
按 doc_id 删除旧块后重建，版本号递增并保留版本日志；用于文档更新后的可回滚索引。
_Avoid_: 重建索引、全量刷新

---

## Step 22 Agent

**ReAct 循环**：
策略输出 `thought + tool/args` 或 `final`，循环执行工具并把 observation 写回历史；
停止条件是 `final`、步数上限、连续错误三者之一。
_Avoid_: Agent 框架、工具调用链

**工具 schema**：
工具名、参数名与必填项的唯一声明；循环据此做参数校验，不信任模型输出。
_Avoid_: 函数签名、tool 描述

**MemorySession**：
记忆操作的归属 + 生命周期作用域（tenant/agent/status），**不包含**对话内容。
_Avoid_: 会话、记忆会话

**usage_hint**：
记忆上下文返回的固定说明串，不参与排序、不按 section 变化。
_Avoid_: 提示词、usage

**support（证据计数）**：
同一条记忆被写入的次数；去重只保留一行，但 support 递增，用于知识晋升的门槛。
_Avoid_: 频次、重复数

**supersede margin**：
新事实取代旧事实所需的最小置信度差（默认 0.1）；不够就记为冲突拒绝，保留旧事实。
_Avoid_: 覆盖阈值、冲突阈值

**同意门（consent gate）**：
伴生 Agent 可以主动建议，但改变用户状态前必须得到显式同意。
_Avoid_: 权限、确认

---

## Step 23 Capstone 可复现

**档位（tier）**：
按设备类别给出的预期基准（`cpu` / `t4` / `v100` / `a10` / `a100` / `gpu`），
由一个具体型号映射而来，用于选择该跑多快、该判多少。
_Avoid_: 设备等级、GPU 类型

**预期窗口（expected window）**：
由**配置本身**推算出的数值区间（tokens、吞吐、总耗时），predict 用，不是某台机器的实测记录。
_Avoid_: 预期值、标准答案

**硬门（hard gate）**：
吞吐必须达到 CPU 基线的 5 倍（约 42.5k tok/s）才能认定"真的在 GPU 上跑"；
低于此值判定失败，而不是"参考范围偏低"。
_Avoid_: 软阈值、警告线

**判定（verdict）**：
把实测与预期窗口比较后的三态结论：符合 / 偏低 / 偏高；缺失表示没有该指标。
_Avoid_: 评分、通过率

**运行证据（run manifest）**：
一次运行的可审计事实：平台、设备、驱动、版本、git commit、config hash、checkpoint 指纹、起止时间、退出码。
没有它，报告里的数字无法核对，且必须如实写"无法核对"。
_Avoid_: 日志、元数据

**历史对照（measured history）**：
同一档位多次实测的序列（`results/measured_history.jsonl`），用于给出"这个平台通常多快"和运行间波动。
与预期窗口并列，**不互相替换**。
_Avoid_: 实测预期、历史预期

---

## Agent 记忆与知识（Step 25–29）

**工作上下文（working context）**：
单次调用里模型实际能看到的 token。压缩、清工具结果、摘要都作用于它。
_Avoid_: 记忆、上下文窗口

**会话状态（session state）**：
一次任务/对话的持久化轨迹（含工具调用与结果），用于连续多轮，不等于跨会话知识。
_Avoid_: 长期记忆、历史

**持久记忆（durable memory）**：
跨会话可检索、可失效的事实与经验条目；有作用域（user/app/agent）、证据计数与生命周期。
_Avoid_: 数据库、向量库

**陈述性知识（declarative knowledge）**：
可被陈述、可被取代的事实；写入需要冲突消解（supersede margin），失效必须可追溯。
_Avoid_: 知识库、事实库

**程序性知识 / 技能（procedural knowledge / skill）**：
可复用的工具或流程；只有通过对照验证才能入库，可回滚。
_Avoid_: 提示词模板、工具

**累积改进（cumulative improvement）**：
带对照、可回滚的能力提升；没有对照组的"变强"不算累积改进。
_Avoid_: 自我进化、自学习

**在线学习（online learning）**：
在本课程中特指依据运行反馈生成候选知识对象/技能的版本，经留出评测与回归门禁决定
提升或拒绝，并可回滚到曾通过门禁的历史版本；模型权重在线更新、未经门禁的自动改写
不称为本课程的在线学习。
_Avoid_: 自学习、自我进化、自动调参

**版本门禁（version gate）**：
候选版本进入 current 前必须通过的判据：留出评测相对当前版本的配对差值 95% CI 下界 > 0，
且回归守护任务零回归；未通过必须记录原因且不得改变 current。
_Avoid_: 评测打分、模型评分

**回滚（rollback）**：
把 current 恢复到曾通过门禁的历史版本，保留全部候选与事件历史；只能回到曾提升的版本，
对当前版本重复回滚是幂等 no-op。
_Avoid_: 删除、重置、撤销记录

**短期记忆（short-term memory）**：
会话内的记忆：进程内存或带 TTL 的本地数据库，会话结束即归档；不承担跨会话检索。
_Avoid_: 本地记忆（"本地"是位置，不是时长）

**长期记忆（long-term memory）**：
跨会话、可审计、可失效的记忆：SQLite 热索引 + 追加日志为真相。
_Avoid_: 文件记忆、持久化文件

**知识对象（knowledge object）**：
参数化、已验证、带 semver 的思维链轨迹（步骤 + 工具调用 + verifier），可反复加载执行；
语义像 DLL，但只是 JSON，不加载任意代码。
_Avoid_: 知识库、技能包、插件

**思维链知识（trace knowledge）**：
以"过程"形式保存的知识（每步工具、参数、结果），区别于只保存结论的事实记忆。
_Avoid_: 推理日志、prompt

**向量索引（vector index）**：
长期记忆的检索加速层，可从追加日志重建；不是真相源，也不是语义理解的保证。
_Avoid_: 向量数据库、embedding 存储

**基础设施安全（infrastructure security）**：
密钥、网络、IAM、依赖与日志的安全；"AI 安全配置"大多属于这一层，而不是模型能力问题。
_Avoid_: AI 安全、模型安全

**提示注入（prompt injection）**：
把工具输出或外部文本当作指令送进模型，导致越权调用或错误动作；防御落点是"工具输出不可信 + 参数校验"。
_Avoid_: 越狱、注入攻击

**领域续训（domain-adaptive continued pretraining）**：
在已有预训练权重上，用某领域语料以更小学习率继续训练；必须与"通用语料续训"做对照才能归因。
_Avoid_: 微调、继续训练

**领域蒸馏（domain distillation）**：
在特定领域语料上，用通过有效教师门槛的教师软标签训练同预算学生；必须同时对照同领域
纯 CE 基线（隔离蒸馏收益）与通用语料纯 CE 基线（领域专用收益），并公开通用集回归诊断。
_Avoid_: 领域微调、领域续训、数据蒸馏

**回放 / 混采（replay）**：
在领域训练中按预注册比例重新混入通用训练样本，用真实 next-token 监督保留部分通用能力；
必须与不混采的同预算对照比较领域收益保留与通用回归缓解，两项都要报告。
_Avoid_: 经验回放（强化学习）、重放日志

**可验证数据包（verifiable data package）**：
一次实验从配置、数据/代码指纹、原始块级评测数组、模型产物到汇总结果与独立校验脚本的完整
可审计集合；只保存聚合指标的摘要不称为完整可验证数据包。
_Avoid_: 指标表、实验报告、原始日志

**知识蒸馏（distillation）**：
用教师模型的软标签（logits/KL，带温度 T）监督更小的学生模型；必须与同规模 from-scratch 对照。
_Avoid_: 压缩、剪枝

**学生-教师（student-teacher）**：
蒸馏中的两个模型；教师更强不构成蒸馏有效的证据，需同预算对照。
_Avoid_: 大小模型、母模型

**有效教师（effective teacher）**：
在同一数据切分、同一 tokenizer 与未参与模型选择的留出评测集上，显著优于同配置学生基线的教师；
未通过该检验的教师不称为"更强教师"或"有效教师"。
_Avoid_: 更大的教师、强教师

**操纵检查（manipulation check）**：
在检验主假设前，先确认实验操纵确实成立的前置检查（如有效教师已显著优于学生基线）；
未通过时停止并记 `manipulation_failed`，不把失败写成主假设 confirmed/refuted。
_Avoid_: 预实验、合理性检查
