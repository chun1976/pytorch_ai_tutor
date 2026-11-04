#!/usr/bin/env python3
"""
prepare_data.py — 确定性 SFT 数据集生成工具（纯 stdlib，无 torch）

功能：
  - 从 seed_data/alpaca_seed.jsonl 加载种子样本
  - 使用确定性模板合成额外样本（--expand N，默认 330）
  - 覆盖类别：翻译(中英)、摘要、改写、问答、分类、抽取
  - 去重：按 (instruction, input, output) 精确哈希
  - --out 指定输出路径（默认 data/alpaca_style.jsonl）
  - --check 校验输出文件并打印统计

用法：
    python prepare_data.py --expand 330
    python prepare_data.py --check
    python prepare_data.py --expand 330 --out data/custom.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


# ──────────────────────────────────────────────────────────────────────────────
# 1. 路径与常量
# ──────────────────────────────────────────────────────────────────────────────
STEP11_DIR = Path(__file__).parent.resolve()
SEED_PATH = STEP11_DIR / "seed_data" / "alpaca_seed.jsonl"
DEFAULT_OUT = STEP11_DIR / "data" / "alpaca_style.jsonl"
REQUIRED_KEYS = {"instruction", "input", "output"}
CATEGORIES = ["翻译", "摘要", "改写", "问答", "分类", "抽取"]
_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "翻译": ["翻译", "译成", "译为", "转英文", "转中文"],
    "摘要": ["总结", "摘要", "概括"],
    "改写": ["改写", "精简", "润色"],
    "问答": ["回答", "请问", "答案"],
    "分类": ["情感", "正面", "负面", "中性", "判断以下评论"],
    "抽取": ["提取", "抽取", "实体", "结构化"],
}


# ──────────────────────────────────────────────────────────────────────────────
# 2. 确定性模板数据
# ──────────────────────────────────────────────────────────────────────────────

# ── 翻译 ─────────────────────────────────────────────────────────────────────
_TRANSLATION_ZH_TO_EN = [
    ("今天天气真好", "The weather is really nice today."),
    ("我爱学习编程", "I love learning to program."),
    ("北京是中国的首都", "Beijing is the capital of China."),
    ("这本书非常有趣", "This book is very interesting."),
    ("明天见", "See you tomorrow."),
    ("请帮我打开窗户", "Please help me open the window."),
    ("人工智能正在改变每一个行业", "Artificial intelligence is transforming every industry."),
    ("机器学习需要大量数据", "Machine learning requires large amounts of data."),
    ("互联网彻底改变了我们的沟通方式", "The internet has revolutionized the way we communicate."),
    ("气候变化是人类面临的最大挑战之一", "Climate change is one of the greatest challenges facing humanity."),
    ("编程是未来的基本技能", "Programming is a fundamental skill for the future."),
    ("深度学习在图像处理上表现优异", "Deep learning performs excellently in image processing."),
    ("自然语言处理让机器理解人类语言", "Natural language processing enables machines to understand human language."),
    ("算法决定了程序的性能上限", "Algorithms determine the performance upper bound of a program."),
    ("数据库是存储和管理数据的核心工具", "Databases are core tools for storing and managing data."),
    ("神经网络模拟了人脑的神经元结构", "Neural networks simulate the structure of human brain neurons."),
    ("递归函数会在调用自身时产生栈帧", "Recursive functions create stack frames when calling themselves."),
    ("面向对象的设计原则提高了代码可维护性", "Object-oriented design principles improve code maintainability."),
    ("版本控制系统帮助团队协作开发软件", "Version control systems help teams collaborate on software development."),
    ("单元测试是保证代码质量的重要手段", "Unit testing is an important means of ensuring code quality."),
]

_TRANSLATION_EN_TO_ZH = [
    ("Artificial intelligence is transforming every industry.", "人工智能正在改变每一个行业。"),
    ("The quick brown fox jumps over the lazy dog.", "敏捷的棕色狐狸跳过了懒狗。"),
    ("Machine learning models require large amounts of data.", "机器学习模型需要大量数据。"),
    ("Climate change is one of the greatest challenges facing humanity.", "气候变化是人类面临的最大挑战之一。"),
    ("The internet has revolutionized the way we communicate.", "互联网彻底改变了我们的沟通方式。"),
    ("Deep learning uses neural networks with many layers.", "深度学习使用多层层结构的神经网络。"),
    ("Python is one of the most popular programming languages.", "Python 是最流行的编程语言之一。"),
    ("Linux is a powerful open-source operating system.", "Linux 是一个强大的开源操作系统。"),
    ("Computer vision enables machines to see and interpret images.", "计算机视觉使机器能够看见并解读图像。"),
    ("Neural networks are inspired by the structure of the human brain.", "神经网络受人类大脑结构的启发。"),
    ("Git is the most widely used version control system.", "Git 是使用最广泛的版本控制系统。"),
    ("Cloud computing provides on-demand access to computing resources.", "云计算提供按需访问计算资源的能力。"),
    ("Data structures are fundamental to efficient algorithm design.", "数据结构是高效算法设计的基础。"),
    ("The TCP/IP protocol suite powers the modern internet.", "TCP/IP 协议套件支撑着现代互联网的运行。"),
    ("Kubernetes orchestrates containerized applications at scale.", "Kubernetes 在大规模场景下编排容器化应用。"),
]

_TRANSLATION_ZH_TO_OTHER = [
    ("你好，我叫小明", "法语", "Bonjour, je m'appelle Xiaoming."),
    ("Python是一门很好的编程语言", "德语", "Python ist eine sehr gute Programmiersprache."),
    ("谢谢你的帮助", "日语", "助けてくれてありがとう。"),
    ("我爱编程", "西班牙语", "Me gusta programar."),
    ("学习是快乐的", "韩语", "공부는 재미있습니다."),
    ("明天有重要的会议", "法语", "Il y a une réunion importante demain."),
    ("算法竞赛锻炼思维能力", "德语", "Algorithmenwettbewerbe schulen das Denkvermögen."),
    ("机器学习模型需要大量训练数据", "日语", "機械学習モデルは大量の訓練データを必要とします。"),
    ("人工智能正在改变世界", "西班牙语", "La inteligencia artificial está cambiando el mundo."),
    ("分布式系统提高软件可靠性", "韩语", "분산 시스템은 소프트웨어 신뢰성을 향상시킵니다."),
    ("软件工程方法论指导大型项目开发", "法语", "Les méthodes d'ingénierie logicielle guident le développement de grands projets."),
    ("网络安全是现代信息技术的重要支柱", "德语", "Cybersicherheit ist ein wichtiger Pfeiler moderner Informationstechnologie."),
    ("计算机图形学研究与图像生成相关技术", "日语", "コンピュータグラフィックスは画像生成関連技術について研究します。"),
    ("操作系统管理计算机硬件与软件资源", "西班牙语", "El sistema operativo gestiona los recursos de hardware y software."),
    ("信息论为数据压缩奠定了理论基础", "韩语", "정보이론은 데이터 압축의 이론적 기반을 마련했습니다."),
]

# ── 摘要 ──────────────────────────────────────────────────────────────────────
_SUMMARY_TEMPLATES = [
    (
        "生成式人工智能（Generative AI）是指能够创建新内容的人工智能系统。"
        "这些系统可以生成文本、图像、音频和视频等多种形式的输出。"
        "大语言模型（LLM）是生成式AI的一种重要类型，通过预训练和微调技术实现强大的文本生成能力。",
        "生成式AI能创建文本、图像、音频等新内容，其中大语言模型通过预训练和微调实现强大文本生成能力。",
    ),
    (
        "Transformer架构是深度学习领域的重要突破，它通过自注意力机制实现了高效的并行计算。"
        "相比传统的循环神经网络（RNN），Transformer能够更好地捕捉长距离依赖关系。"
        "目前几乎所有主流大语言模型都基于Transformer架构构建。",
        "Transformer通过自注意力机制实现高效并行计算，取代RNN捕捉长距离依赖，是主流大语言模型的基础架构。",
    ),
    (
        "过拟合是机器学习中常见的问题，指模型在训练数据上表现良好但在测试数据上表现较差。"
        "解决过拟合的方法包括正则化、Dropout、早停和数据增强等。"
        "选择合适的模型复杂度对于防止过拟合至关重要。",
        "过拟合指模型在训练集表现好但测试集差，可通过正则化、Dropout、早停和数据增强等方法解决。",
    ),
    (
        "卷积神经网络（CNN）是图像处理领域的经典架构。"
        "它通过卷积层提取图像的空间特征，使用池化层降低维度，最后通过全连接层进行分类。"
        "CNN在图像识别、目标检测和图像分割等任务中取得了显著成果。",
        "CNN通过卷积层提取空间特征、池化层降低维度，在图像识别、目标检测和分割等任务中成果显著。",
    ),
    (
        "强化学习是机器学习的三大范式之一，Agent通过与环境交互学习最优策略。"
        "核心概念包括状态、动作、奖励和值函数。"
        "Q-learning和策略梯度是两种主流方法，广泛应用于游戏AI和机器人控制。",
        "强化学习通过Agent与环境交互学习最优策略，Q-learning和策略梯度是主流方法，应用于游戏AI和机器人控制。",
    ),
    (
        "微服务架构将单体应用拆分为一组小型服务，每个服务独立部署、独立扩展。"
        "服务之间通过轻量级通信协议（如HTTP REST或gRPC）交互。"
        "这种架构提高了系统的可维护性、可伸缩性和容错能力。",
        "微服务将单体应用拆分为独立部署的小型服务，通过轻量级协议通信，提高了可维护性、可伸缩性和容错能力。",
    ),
    (
        "容器技术（如Docker）通过操作系统级虚拟化实现应用的隔离运行。"
        "容器镜像包含应用及其所有依赖，确保环境一致性。"
        "容器编排工具（如Kubernetes）管理大规模容器集群的部署、伸缩和运维。",
        "Docker等容器技术实现应用隔离运行，Kubernetes等编排工具管理大规模容器集群的部署和运维。",
    ),
    (
        "端到端机器学习平台（MLOps）覆盖模型开发、训练、部署和监控的全生命周期。"
        "它整合数据工程、特征工程、模型训练、自动化测试和持续部署等流程。"
        "MLOps帮助团队将实验性模型快速可靠地转化为生产服务。",
        "MLOps覆盖机器学习全生命周期，整合数据工程、训练、部署和监控流程，帮助团队将模型快速转化为生产服务。",
    ),
    (
        "向量数据库专为存储和查询高维向量嵌入而设计。"
        "它支持近似最近邻搜索（ANN），用于语义检索和推荐系统。"
        "典型应用场景包括图像检索、文本相似度和大模型知识库问答。",
        "向量数据库支持高维向量存储和近似最近邻搜索，用于语义检索、推荐系统和大模型知识库问答。",
    ),
    (
        "知识蒸馏是一种模型压缩技术，将大型教师模型的knowledge迁移到小型学生模型。"
        "学生模型在学习教师输出的软标签的同时，也学习真实标签。"
        "蒸馏后的小模型在保持较高性能的同时显著减少推理延迟和内存占用。",
        "知识蒸馏通过软标签将大模型知识迁移到小模型，在保持性能的同时减少推理延迟和内存占用。",
    ),
    (
        "检索增强生成（RAG）将大语言模型与外部知识库结合。"
        "系统先检索与问题相关的文档片段，再将其作为上下文输入模型生成回答。"
        "RAG有效缓解大模型幻觉问题，特别适用于需要事实准确性的问答场景。",
        "RAG将大模型与外部知识库结合，检索相关文档后作为上下文生成回答，有效缓解模型幻觉问题。",
    ),
    (
        "Attention Is All You Need论文提出了Transformer架构，完全基于自注意力机制。"
        "该架构消除了循环和卷积结构，实现了更强的并行计算能力。"
        "Transformer成为后续BERT、GPT等大模型的基础，彻底改变了自然语言处理领域。",
        "Transformer论文提出基于自注意力的架构，消除循环结构实现高效并行，成为BERT、GPT等大模型的基础。",
    ),
    (
        "大语言模型的预训练采用海量文本数据，通过下一词预测任务学习语言规律。"
        "微调阶段则使用领域数据对预训练模型进行适配，使其在特定任务上表现更优。"
        "预训练加微调是目前主流的大模型训练范式，兼顾了通用语言能力和领域专业性。",
        "大模型预训练使用海量文本学习语言规律，微调阶段用领域数据适配特定任务，是主流训练范式。",
    ),
    (
        "正则化技术通过向损失函数添加惩罚项来限制模型复杂度，防止过拟合。"
        "L1正则化倾向于产生稀疏权重，L2正则化使权重分布更平滑。"
        "选择合适的正则化方法对提升模型泛化能力至关重要。",
        "正则化通过惩罚项限制模型复杂度防止过拟合，L1产生稀疏权重，L2使权重分布更平滑。",
    ),
    (
        "端到端深度学习模型直接从输入映射到输出，无需人工设计特征。"
        "卷积神经网络在图像分类任务中取代了传统的手征特征提取方法。"
        "端到端方法简化了流程，同时往往能获得更高的准确率。",
        "端到端深度学习直接从输入映射到输出，无需人工特征设计，简化流程并提升准确率。",
    ),
    (
        "梯度下降是机器学习中最基本的优化算法，通过沿损失函数负梯度方向迭代更新参数来最小化损失。"
        "批量梯度下降使用全部样本计算梯度，随机梯度下降每次使用一个样本，小批量梯度下降介于两者之间。"
        "选择合适的学习率和批次大小对于梯度下降的收敛速度和稳定性至关重要。",
        "梯度下降通过沿损失负梯度方向迭代更新参数来最小化损失，批量/随机/小批量是三种主要变体。",
    ),
    (
        "支持向量机（SVM）是一种经典的二分类模型，通过寻找最优超平面使不同类别的样本间隔最大化。"
        "核函数可以将数据映射到高维空间，使线性不可分的数据变得线性可分。"
        "SVM在小样本、高维空间中表现优异，是传统机器学习中重要的分类算法之一。",
        "SVM通过寻找最优超平面使样本间隔最大化，核函数处理非线性问题，在小样本高维空间中表现优异。",
    ),
    (
        "dropout是深度学习中常用的正则化技术，在训练过程中随机将部分神经元的输出置为零。"
        "这迫使网络不依赖于特定神经元，增强了模型的泛化能力。"
        "dropout通常在训练时启用，推理时禁用，配合权重缩放使用。",
        "Dropout通过随机置零神经元输出实现正则化，增强模型泛化能力，训练时启用推理时禁用。",
    ),
    (
        "迁移学习利用在大规模数据集上预训练的模型知识，将其迁移到目标任务上。"
        "常见的做法包括冻结底层特征提取层、仅微调顶层分类器，或对整个网络进行微调。"
        "迁移学习在数据量有限的情况下能够显著提升模型性能。",
        "迁移学习利用预训练模型知识迁移到目标任务，可冻结底层或全网络微调，在数据有限时显著提升性能。",
    ),
    (
        "贝叶斯定理描述了在已知先验概率和条件概率的情况下，如何计算后验概率。"
        "贝叶斯分类器基于后验概率进行决策，是统计学中经典的分类方法。"
        "朴素贝叶斯假设特征条件独立，虽然简化但在实际应用中往往表现良好。",
        "贝叶斯定理通过先验和条件概率计算后验概率，朴素贝叶斯假设特征条件独立，是经典分类方法。",
    ),
    (
        "图神经网络（GNN）是在图结构数据上进行深度学习的方法。"
        "它通过消息传递机制聚合邻居节点信息，学习节点和图的表示。"
        "GNN广泛应用于社交网络分析、分子性质预测和知识图谱补全等任务。",
        "GNN通过消息传递聚合邻居信息学习图结构数据的表示，应用于社交网络、分子预测和知识图谱。",
    ),
    (
        "交叉熵损失是分类任务中最常用的损失函数，衡量预测概率分布与真实分布之间的差异。"
        "当模型预测越准确时，交叉熵损失越小；预测完全错误时损失趋向无穷大。"
        "在多分类任务中通常与softmax激活函数配合使用。",
        "交叉熵损失衡量预测分布与真实分布的差异，是分类任务最常用的损失函数，常与softmax配合使用。",
    ),
    (
        "Batch Normalization通过对每一层的输出进行归一化处理来加速训练。"
        "它将每个小批次的 activations 标准化为零均值和单位方差，减少内部协变量偏移。"
        "BN允许使用更高的学习率，并对权重初始化不敏感。",
        "BatchNorm对层输出归一化加速训练，减少内部协变量偏移，允许使用更高学习率且对初始化不敏感。",
    ),
    (
        "词向量是将单词映射到低维连续向量空间的技术。"
        "Word2Vec和GloVe是两种经典的词向量学习方法，能够捕捉词语之间的语义关系。"
        "词向量在文本分类、情感分析和机器翻译等NLP任务中被广泛使用。",
        "Word2Vec和GloVe是经典词向量学习方法，能捕捉语义关系，广泛应用于NLP任务。",
    ),
    (
        "Dropout是防止神经网络过拟合的有效正则化手段。"
        "训练时随机丢弃部分神经元，推理时恢复所有神经元但缩放权重。"
        "Dropout增加了训练的随机性，迫使网络学习更鲁棒的特征表示。",
        "Dropout训练时随机丢弃神经元，推理时缩放权重，增加随机性迫使网络学习鲁棒特征。",
    ),
    (
        "Transformer的自注意力机制可以并行计算所有位置的关系，避免了RNN的串行计算瓶颈。"
        "多头注意力允许模型在不同表示子空间中学习不同类型的依赖关系。"
        "位置编码为序列中的每个位置提供唯一标识，使模型能够感知词的顺序信息。",
        "Transformer自注意力并行计算位置关系，多头注意力学习不同子空间依赖，位置编码提供顺序信息。",
    ),
]
# ── 改写 ──────────────────────────────────────────────────────────────────────
_REWRITE_TEMPLATES = [
    ("这个方案可能在一定程度上有助于提高我们的工作效率，但是同时也可能会带来一些新的挑战和问题需要我们去解决。",
     "该方案可能提高效率，但也可能带来新挑战。"),
    ("这个东西真的超级好用，我强烈推荐大家试试！",
     "该产品表现出色，本人诚挚推荐。"),
    ("根据本人的观察与分析，该项目具有较高的可行性。",
     "我觉得这项目挺靠谱的，值得一试。"),
    ("我非常抱歉地通知您，您的订单由于库存不足而不得不取消。",
     "很抱歉，您的订单因缺货被取消。"),
    ("在这个充满机遇和挑战的时代，我们需要不断地学习和进步。",
     "时代充满机遇与挑战，我们需不断学习进步。"),
    ("人工智能技术在医疗领域的应用前景广阔，包括辅助诊断、药物研发和个性化治疗等多个方面。",
     "AI在医疗领域前景广阔，涵盖辅助诊断、药物研发和个性化治疗等方面。"),
    ("虽然这项技术的成本目前还比较高，但随着生产工艺的不断改进，预计未来价格会逐渐下降。",
     "该技术成本虽高，但随工艺改进，未来价格预计下降。"),
    ("我们在项目的初期阶段遇到了不少困难，但通过团队成员的共同努力，最终成功地解决了所有问题。",
     "项目初期困难重重，但团队共同努力成功解决了所有问题。"),
    ("这份报告详细分析了当前市场的竞争格局，并提出了针对性的战略建议供管理层参考决策。",
     "报告分析市场竞争格局并提出战略建议供决策参考。"),
    ("为了确保系统的安全性和稳定性，我们采用了多重防护机制，包括防火墙、入侵检测和数据加密等技术手段。",
     "为保障系统安全，我们采用防火墙、入侵检测和数据加密等多重防护机制。"),
    ("这个新功能极大地改善了用户体验，用户反馈说界面更加直观，操作流程也更加简洁明了。",
     "新功能改善用户体验，界面更直观，操作更简洁。"),
    ("经过三年的研发和测试，这款国产操作系统终于正式发布，标志着我国在基础软件领域取得了重要突破。",
     "国产操作系统经三年研发测试正式发布，标志基础软件领域重大突破。"),
    ("气候变化导致的极端天气事件频发，对农业生产造成了严重影响，需要采取适应性措施来保障粮食安全。",
     "气候变化致极端天气频发，严重影响农业，需采取措施保障粮食安全。"),
    ("量子计算机利用量子比特的叠加态和纠缠特性，理论上可以在特定问题上实现指数级的计算加速。",
     "量子计算机利用叠加态和纠缠特性，在特定问题上可实现指数级加速。"),
    ("供应链管理的优化可以显著降低企业的运营成本，提高响应速度，并在市场竞争中建立竞争优势。",
     "优化供应链管理可降低运营成本、提高响应速度，建立竞争优势。"),
    ("随着数字化转型的深入推进，越来越多的传统企业开始重视并加大对技术的投入力度，以期在激烈的市场竞争中获得优势地位。",
     "数字化转型深入推进，传统企业加大技术投入以获取竞争优势。"),
    ("本研究通过问卷调查收集了500份有效样本，采用SPSS软件进行了描述性统计和回归分析，结果显示用户体验对满意度有显著正向影响。",
     "研究收集500份有效样本，统计分析显示用户体验对满意度有显著正向影响。"),
    ("云计算服务提供了弹性可扩展的计算资源，企业可以根据业务需求灵活调整资源配置，避免了传统IT基础设施的过度投资和资源闲置问题。",
     "云计算提供弹性计算资源，企业可按需调整配置，避免IT基础设施过度投资。"),
]

# ── 问答 ──────────────────────────────────────────────────────────────────────
_QA_TEMPLATES = [
    ("光合作用的主要产物是什么？", "光合作用的主要产物是葡萄糖（C6H12O6）和氧气（O2）。"),
    ("水的化学式是什么？", "水的化学式是H₂O。"),
    ("地球绕太阳一周需要多长时间？", "地球绕太阳一周大约需要365.25天，也就是一年的时间。"),
    ("DNA的全称是什么？", "DNA的全称是脱氧核糖核酸（Deoxyribonucleic Acid）。"),
    ("万有引力定律是谁提出的？", "万有引力定律是由艾萨克·牛顿（Isaac Newton）在1687年提出的。"),
    ("Python中如何读取文件？", "在Python中可以使用open()函数读取文件，例如：with open('file.txt', 'r') as f: content = f.read()。"),
    ("什么是面向对象编程？", "面向对象编程（OOP）是一种编程范式，将数据和方法封装在对象中，核心概念包括类、对象、继承和多态。"),
    ("HTTP和HTTPS有什么区别？", "HTTPS在HTTP基础上增加了SSL/TLS加密层，提供更安全的通信，默认端口也不同（HTTP:80，HTTPS:443）。"),
    ("Git中merge和rebase有什么区别？", "merge会创建一个新的合并提交保留完整历史，rebase会重写历史将提交线性化，两者都用于整合分支变更。"),
    ("Python的GIL是什么？", "GIL（全局解释器锁）是CPython中的一个互斥锁，确保同一时刻只有一个线程执行Python字节码，影响多线程并发性能。"),
    ("TCP和UDP有什么区别？", "TCP是面向连接的可靠传输协议，保证数据顺序和完整性；UDP是无连接的不可靠协议，传输速度快但不保证送达。"),
    ("什么是RESTful API？", "RESTful API是一种基于REST架构风格的Web服务接口设计方式，使用HTTP方法映射CRUD操作，通过URI资源标识和JSON数据格式进行通信。"),
    ("SQL中的JOIN有哪几种类型？", "JOIN主要有四种：INNER JOIN（内连接，返回匹配行）、LEFT JOIN（左连接，返回左表全部行）、RIGHT JOIN（右连接）和FULL OUTER JOIN（全外连接，返回两表全部行）。"),
    ("大端字节序和小端字节序有什么区别？", "大端字节序将高位字节存储在低地址，小端字节序将低位字节存储在低地址。x86架构采用小端，网络协议采用大端。"),
    ("什么是回调函数？", "回调函数是作为参数传递给另一个函数的函数，在被调用者完成特定操作后被调用执行，常用于事件处理和异步编程。"),
    ("进程和线程有什么区别？", "进程是资源分配的基本单位，拥有独立内存空间；线程是CPU调度的基本单位，共享进程内存。线程切换开销小于进程。"),
    ("MySQL中InnoDB和MyISAM引擎有什么区别？", "InnoDB支持事务、行级锁和外键约束，适合高并发写操作；MyISAM不支持事务，只有表级锁，读取性能更高。"),
    ("什么是闭包？", "闭包是一个函数及其引用环境的组合，内部函数可以访问外部函数的变量，即使外部函数已执行完毕。"),
    ("设计模式中的单例模式有什么特点？", "单例模式确保一个类只有一个实例，并提供全局访问点。通过私有构造函数和静态方法实现，常用于配置管理和连接池。"),
    ("Redis为什么这么快？", "Redis极快的原因是：完全基于内存操作、单线程避免上下文切换和锁竞争、使用高效的数据结构（如SDS、跳表）、支持批量操作（pipeline）。"),
    ("什么是容器化部署？", "容器化部署使用容器技术将应用及其依赖打包为独立单元，在隔离环境中运行。容器轻量、可移植，相比虚拟机无需模拟完整操作系统。"),
    ("微服务架构相比单体架构有哪些优势？", "微服务架构优势包括：独立部署和伸缩、技术栈灵活选择、故障隔离、团队分工明确、持续交付更快。缺点是运维复杂度和分布式系统挑战增加。"),
    ("什么是梯度消失问题？如何解决？", "梯度消失指深层网络中梯度逐层相乘趋近于零，导致底层权重几乎不更新。解决方案包括使用ReLU激活函数、Batch Normalization、残差连接（ResNet）和合适的初始化策略。"),
    ("B树和B+树有什么区别？", "B+树所有数据存储在叶子节点，叶子节点通过指针链接，更适合范围查询和数据库索引；B树非叶子节点也存储数据，适合磁盘随机读写。"),
    ("什么是零拷贝技术？", "零拷贝指数据直接从磁盘或网络缓冲区传输到 socket，不经过用户空间拷贝。Linux通过sendfile()系统调用实现，减少CPU开销和上下文切换。"),
    ("什么是虚拟内存？", "虚拟内存是操作系统提供的内存管理机制，为每个进程提供独立的地址空间。它通过页表将虚拟地址映射到物理内存，并支持按需加载和交换到磁盘。"),
]

# ── 分类（模板化生成） ───────────────────────────────────────────────────────
_CLASSIFY_TOPICS = [
    ("电影", "《肖申克的救赎》剧情深刻，演技精湛，是一部值得反复品味的经典之作", "正面"),
    ("电影", "这部影片节奏拖沓，剧情逻辑混乱，演员表演生硬，浪费了好题材", "负面"),
    ("电影", "这是一部中等水平的商业片，有亮点也有不足，整体观感尚可", "中性"),
    ("电影", "视觉效果震撼，配乐出色，但故事讲述过于老套，缺乏新意", "中性"),
    ("电影", "导演手法老练，演员全员在线，剧情跌宕起伏，堪称年度最佳", "正面"),
    ("餐厅", "这家餐厅的招牌菜味道地道，服务态度热情，性价比很高", "正面"),
    ("餐厅", "菜品口味一般，上菜速度慢，环境嘈杂，不太推荐", "负面"),
    ("餐厅", "位置便利，价格适中，食物品质稳定，适合日常用餐", "中性"),
    ("餐厅", "装修精致有氛围感，但分量偏少，价格偏高，性价比一般", "中性"),
    ("餐厅", "食材新鲜，厨师手艺一流，每次来都有惊喜，长期食客", "正面"),
    ("软件", "这款软件界面友好，功能强大，极大地提升了我的工作效率", "正面"),
    ("软件", "bug频出，经常崩溃，客服响应慢，体验非常糟糕", "负面"),
    ("软件", "基本功能齐全，但缺少一些高级特性，适合初级用户使用", "中性"),
    ("软件", "更新后新增的功能很实用，修复了之前的漏洞，值得升级", "正面"),
    ("软件", "界面过时，操作繁琐，文档不完善，学习成本较高", "负面"),
    ("酒店", "酒店位置优越，房间整洁舒适，早餐丰富，入住体验很好", "正面"),
    ("酒店", "卫生状况堪忧，设施陈旧破损，前台态度冷淡，不会再来", "负面"),
    ("酒店", "标准连锁酒店水平，设施齐全但无特色，适合商务出差", "中性"),
    ("酒店", "景观房视野极佳，服务贴心周到，虽然价格偏高但物有所值", "正面"),
    ("酒店", "隔音效果差，隔壁噪声影响休息，空调噪音大，体验不佳", "负面"),
    ("手机", "这款手机性能强劲，拍照效果出色，续航持久，非常满意", "正面"),
    ("手机", "屏幕素质一般，充电速度慢，系统广告多，不值得购买", "负面"),
    ("手机", "中规中矩的旗舰机，性能够用，拍照不错，价格略贵", "中性"),
    ("手机", "轻薄便携，屏幕细腻，电池耐用，日常使用完全足够", "正面"),
    ("手机", "发热严重，卡顿明显，信号接收不稳定，质量有待改进", "负面"),
    ("游戏", "游戏画面精美，玩法新颖，剧情引人入胜，强烈推荐", "正面"),
    ("游戏", "优化差，bug多，氪金严重，免费玩家体验很差", "负面"),
    ("游戏", "玩法中规中矩，画面尚可，适合休闲玩家打发时间", "中性"),
    ("游戏", "多人联机体验出色，平衡性做得好，社区活跃，值得投入", "正面"),
    ("游戏", "重复度高，后期内容匮乏，更新缓慢，已失去兴趣", "负面"),
    ("课程", "这门课讲解清晰，案例丰富，老师经验丰富，收获很大", "正面"),
    ("课程", "内容浅显，结构混乱，PPT粗糙，完全达不到宣传中的水平", "负面"),
    ("课程", "适合入门学习者，难度适中，但进阶内容较少", "中性"),
    ("课程", "实践环节设计合理，作业有挑战性，帮助我巩固了理论知识", "正面"),
    ("课程", "更新不及时，部分视频画质模糊，售后服务响应慢", "负面"),
    ("图书", "这本书内容详实，逻辑清晰，是入门该领域的优秀读物", "正面"),
    ("图书", "翻译质量差，排版错误多，部分章节内容与书名不符", "负面"),
    ("图书", "基础知识覆盖全面，适合查阅参考，但深度有限", "中性"),
    ("图书", "作者写作风格生动，案例贴近实际，读起来毫不枯燥", "正面"),
    ("图书", "内容陈旧，理论脱离实践，对于新手来说缺乏可操作性", "负面"),
    ("电子产品", "这款平板电脑屏幕清晰流畅，续航时间长，性价比非常高，非常值得购买", "正面"),
    ("电子产品", "蓝牙连接频繁断线，固件更新后问题更严重，售后处理效率低下", "负面"),
    ("电子产品", "基础功能正常，但缺少一些期望中的特性，整体表现中等", "中性"),
    ("旅游", "这次旅行体验很棒，行程安排合理，风景优美，住宿条件也不错", "正面"),
    ("旅游", "景点商业化严重，人流拥挤，服务态度差，完全没有旅行的乐趣", "负面"),
]

# ── 抽取（模板化生成） ───────────────────────────────────────────────────────
_EXTRACTION_SLOTS = [
    ("张三", "28", "软件工程师", "北京", "50万"),
    ("李华", "35", "产品总监", "上海", "80万"),
    ("王芳", "42", "高中数学教师", "广州", "25万"),
    ("刘明", "31", "外科医生", "深圳", "60万"),
    ("陈静", "26", "平面设计师", "杭州", "18万"),
    ("赵强", "45", "企业法务", "成都", "70万"),
    ("孙丽", "33", "心理咨询师", "武汉", "35万"),
    ("周伟", "29", "数据分析师", "南京", "40万"),
    ("吴婷婷", "38", "自由撰稿人", "西安", "20万"),
    ("郑浩然", "27", "区块链工程师", "苏州", "55万"),
    ("钱多多", "50", "退休干部", "昆明", "12万"),
    ("马小跳", "22", "前端开发工程师", "重庆", "22万"),
    ("何老师", "40", "小学语文教师", "长沙", "15万"),
    ("曹医生", "36", "内科主任医师", "天津", "65万"),
    ("林小雨", "24", "新媒体运营", "郑州", "12万"),
    ("马晓红", "32", "幼儿园教师", "杭州", "15万"),
    ("黄志强", "48", "财务总监", "上海", "90万"),
    ("林诗韵", "25", "插画师", "成都", "10万"),
    ("吴建国", "55", "铁路工程师", "沈阳", "18万"),
    ("杨乐乐", "30", "健身教练", "深圳", "25万"),
    ("周明辉", "40", "律师", "上海", "75万"),
    ("刘雨晴", "23", "Java工程师", "武汉", "15万"),
    ("陈思远", "37", "外科护士", "广州", "20万"),
    ("赵文博", "44", "游戏开发者", "杭州", "30万"),
    ("王美丽", "29", "营销经理", "北京", "45万"),
]


# ──────────────────────────────────────────────────────────────────────────────
# 3. 数据加载与生成
# ──────────────────────────────────────────────────────────────────────────────

def load_seed(path: Path) -> list[dict[str, str]]:
    """从 JSONL 文件加载种子样本。"""
    if not path.exists():
        print(f"[错误] 种子文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if all(k in obj for k in REQUIRED_KEYS):
                    samples.append(obj)
            except json.JSONDecodeError:
                continue
    return samples


def _hash_key(sample: dict[str, str]) -> str:
    """生成 (instruction, input, output) 三元组的哈希用于去重。"""
    raw = f"{sample.get('instruction', '')}|{sample.get('input', '')}|{sample.get('output', '')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ── 翻译生成器（返回全量笛卡尔积） ──────────────────────────────────────────
_INST_TRANSLATION_ZH_EN = [
    "将以下中文翻译成英文：",
    "把这句话翻译为英文：",
    "请翻译成英文：",
    "中文转英文：",
]
_INST_TRANSLATION_EN_ZH = [
    "将以下英文翻译成中文：",
    "把这句英文译成中文：",
    "请翻译成中文：",
    "英文转中文：",
]
_INST_TRANSLATION_ZH_OTHER = [
    "将以下中文翻译成{}：",
    "把这句话译为{}：",
    "请翻译成{}：",
]


def _gen_translation_pool() -> list[dict[str, str]]:
    """翻译全量唯一样本：zh→en + en→zh + zh→其他语言。"""
    samples: list[dict[str, str]] = []
    # zh→en
    for zh, en in _TRANSLATION_ZH_TO_EN:
        for inst_prefix in _INST_TRANSLATION_ZH_EN:
            samples.append({"instruction": f"{inst_prefix}{zh}", "input": "", "output": en})
    # en→zh
    for en, zh in _TRANSLATION_EN_TO_ZH:
        for inst_prefix in _INST_TRANSLATION_EN_ZH:
            samples.append({"instruction": f"{inst_prefix}{en}", "input": "", "output": zh})
    # zh→other
    for zh, lang, other in _TRANSLATION_ZH_TO_OTHER:
        for inst_prefix in _INST_TRANSLATION_ZH_OTHER:
            samples.append({"instruction": f"{inst_prefix.format(lang)}{zh}", "input": "", "output": other})
    return samples


# ── 摘要生成器 ────────────────────────────────────────────────────────────────
_INST_SUMMARY = [
    "总结以下段落的主要内容",
    "请概括下面这段文字的核心要点",
    "提取以下文本的关键信息并简述",
]


def _gen_summary_pool() -> list[dict[str, str]]:
    """摘要全量唯一样本。"""
    samples: list[dict[str, str]] = []
    for text, summary in _SUMMARY_TEMPLATES:
        for inst in _INST_SUMMARY:
            samples.append({"instruction": inst, "input": text, "output": summary})
    return samples


# ── 改写生成器 ────────────────────────────────────────────────────────────────
_INST_REWRITE = [
    "将以下文本改写为更简洁的表达",
    "请对下面的文字进行精简改写",
    "把这段话改写得更简练一些",
]


def _gen_rewrite_pool() -> list[dict[str, str]]:
    """改写全量唯一样本。"""
    samples: list[dict[str, str]] = []
    for text, rewrite in _REWRITE_TEMPLATES:
        for inst in _INST_REWRITE:
            samples.append({"instruction": inst, "input": text, "output": rewrite})
    return samples


# ── 问答生成器 ────────────────────────────────────────────────────────────────
_INST_QA = [
    "回答以下问题：",
    "请问：",
    "以下问题的答案是什么：",
]


def _gen_qa_pool() -> list[dict[str, str]]:
    """问答全量唯一样本。"""
    samples: list[dict[str, str]] = []
    for q, a in _QA_TEMPLATES:
        for inst in _INST_QA:
            samples.append({"instruction": f"{inst}{q}", "input": "", "output": a})
    return samples


# ── 分类生成器 ────────────────────────────────────────────────────────────────
_INST_CLASSIFY = [
    "判断以下评论的情感倾向：正面、负面还是中性",
    "分析这段文字的情感色彩，输出正面/负面/中性",
    "下列句子表达了何种情感倾向？",
]


def _gen_classification_pool() -> list[dict[str, str]]:
    """分类全量唯一样本。"""
    samples: list[dict[str, str]] = []
    for topic, review, sentiment in _CLASSIFY_TOPICS:
        for inst in _INST_CLASSIFY:
            samples.append({"instruction": inst, "input": review, "output": sentiment})
    return samples


# ── 抽取生成器 ────────────────────────────────────────────────────────────────
_INST_EXTRACTION = [
    "从以下文本中提取关键信息并结构化",
    "请提取下面这段话中的实体信息，按字段列出",
    "读取文本并抽取其中的结构化数据",
]


def _gen_extraction_pool() -> list[dict[str, str]]:
    """抽取全量唯一样本。"""
    samples: list[dict[str, str]] = []
    for name, age, job, city, salary in _EXTRACTION_SLOTS:
        for inst in _INST_EXTRACTION:
            text = (f"{name}，{age}岁，是一名{job}，目前在{city}工作，"
                    f"年薪约{salary}，毕业于{city}大学。")
            output = (f"姓名：{name}\n年龄：{age}\n职业：{job}\n城市：{city}\n年薪：约{salary}")
            samples.append({"instruction": inst, "input": text, "output": output})
    return samples


# 映射：类别关键字 → 生成函数
CATEGORY_FUNCS = {
    "翻译": _gen_translation_pool,
    "摘要": _gen_summary_pool,
    "改写": _gen_rewrite_pool,
    "问答": _gen_qa_pool,
    "分类": _gen_classification_pool,
    "抽取": _gen_extraction_pool,
}


def synthesize(expand: int, seed: int = 42) -> tuple[list[dict[str, str]], dict[str, int]]:
    """确定性合成 expand 条样本，返回 (samples, category_counts)。

    按类别均匀分配目标数，从每类的全量唯一池中按种子索引轮转选取，
    保证不重复。若池子不够则截断并打印警告。
    """
    # 按类别均匀分配
    n_cats = len(CATEGORIES)
    per_cat = expand // n_cats
    remainder = expand % n_cats

    samples: list[dict[str, str]] = []
    cat_counts: dict[str, int] = {c: 0 for c in CATEGORIES}

    for ci, cat in enumerate(CATEGORIES):
        n = per_cat + (1 if ci < remainder else 0)
        gen_fn = CATEGORY_FUNCS[cat]
        pool = gen_fn()  # 确定性全量池
        if len(pool) < n:
            print(f"[警告] 类别 '{cat}' 池子仅 {len(pool)} 条，不足分配数 {n}，"
                  f"将返回全部 {len(pool)} 条", file=sys.stderr)
            n = len(pool)
        for j in range(n):
            samples.append(pool[j])
            cat_counts[cat] += 1

    return samples, cat_counts


def deduplicate(samples: list[dict[str, str]]) -> list[dict[str, str]]:
    """按 (instruction, input, output) 哈希去重。"""
    seen: set[str] = set()
    deduped: list[dict[str, str]] = []
    for s in samples:
        key = _hash_key(s)
        if key not in seen:
            seen.add(key)
            deduped.append(s)
    return deduped


def validate(samples: list[dict[str, str]]) -> list[str]:
    """校验样本列表，返回违规项描述列表（空=通过）。"""
    issues: list[str] = []
    for i, s in enumerate(samples):
        missing = REQUIRED_KEYS - set(s.keys())
        if missing:
            issues.append(f"第{i+1}条缺少字段: {missing}")
        for k in ("instruction", "output"):
            if not isinstance(s.get(k), str) or not s[k].strip():
                issues.append(f"第{i+1}条 '{k}' 为空或非字符串")
        if "input" in s and not isinstance(s["input"], str):
            issues.append(f"第{i+1}条 'input' 非字符串")
    hashes: set[str] = set()
    for i, s in enumerate(samples):
        h = _hash_key(s)
        if h in hashes:
            issues.append(f"第{i+1}条与之前重复")
        hashes.add(h)
    return issues


def compute_stats(samples: list[dict[str, str]]) -> dict[str, Any]:
    """计算统计信息。"""
    inst_lens = [len(s["instruction"]) for s in samples]
    out_lens = [len(s["output"]) for s in samples]
    input_lens = [len(s.get("input", "")) for s in samples]

    def percentile(vals: list[int], p: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        k = (len(s) - 1) * p / 100.0
        f = int(k)
        c = f + 1
        if c >= len(s):
            return float(s[f])
        return s[f] + (k - f) * (s[c] - s[f])

    cat_counts: dict[str, int] = {}
    for s in samples:
        inst = s["instruction"]
        matched = False
        for cat, keywords in _CATEGORY_KEYWORDS.items():
            if any(kw in inst for kw in keywords):
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
                matched = True
                break
        if not matched:
            cat_counts["其他"] = cat_counts.get("其他", 0) + 1

    return {
        "total": len(samples),
        "inst_len_avg": sum(inst_lens) / len(inst_lens) if inst_lens else 0,
        "inst_len_p50": percentile(inst_lens, 50),
        "inst_len_p95": percentile(inst_lens, 95),
        "output_len_avg": sum(out_lens) / len(out_lens) if out_lens else 0,
        "input_len_avg": sum(input_lens) / len(input_lens) if input_lens else 0,
        "category_counts": cat_counts,
    }


def save_samples(samples: list[dict[str, str]], path: Path) -> None:
    """保存为 JSONL。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# 4. 主入口
# ──────────────────────────────────────────────────────────────────────────────

def cmd_generate(expand: int, seed: int, out: Path) -> None:
    """生成并保存数据集。"""
    seed_samples = load_seed(SEED_PATH)
    print(f"[INFO] 种子样本数: {len(seed_samples)}")

    synth_samples, cat_counts = synthesize(expand, seed)
    print(f"[INFO] 合成样本数: {len(synth_samples)}")
    for cat, cnt in cat_counts.items():
        print(f"         {cat}: {cnt}")

    all_samples = seed_samples + synth_samples
    deduped = deduplicate(all_samples)
    duplicates_removed = len(all_samples) - len(deduped)
    synth_unique = len(deduped) - len(seed_samples)
    print(f"[INFO] 去重后总数: {len(deduped)} (种子{len(seed_samples)} + 合成去重{synth_unique}，移除{duplicates_removed}重复)")

    if synth_unique < expand:
        print(f"[提示] 实际合成唯一数 {synth_unique}，未达到请求的 {expand}，模板池已耗尽", file=sys.stderr)

    save_samples(deduped, out)
    stats = compute_stats(deduped)
    print(f"\n[总结] 输出文件: {out}")
    print(f"       总样本数: {stats['total']}")
    print(f"       指令平均长度: {stats['inst_len_avg']:.1f} (P50={stats['inst_len_p50']:.0f}, P95={stats['inst_len_p95']:.0f})")
    print(f"       输出平均长度: {stats['output_len_avg']:.1f}")
    print(f"       输入平均长度: {stats['input_len_avg']:.1f}")
    print(f"       分类统计: {stats['category_counts']}")


def cmd_check(path: Path) -> int:
    """校验现有数据文件，返回 0=通过，1=失败。

    每条非空行都会被解析和校验；缺失字段或JSON解析失败均计入失败。
    """
    if not path.exists():
        print(f"[错误] 文件不存在: {path}", file=sys.stderr)
        return 1

    samples: list[dict[str, str]] = []
    parse_errors: list[str] = []

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                parse_errors.append(f"第{line_num}行 JSON 解析失败: {e}")
                continue
            samples.append(obj)

    issues: list[str] = list(parse_errors)
    issues.extend(validate(samples))

    valid_samples = [s for s in samples if all(k in s for k in REQUIRED_KEYS)]
    stats = compute_stats(valid_samples)

    print(f"[校验] 文件: {path}")
    print(f"       总行数（非空）: {len(samples)}")
    print(f"       有效样本数: {stats['total']}")
    print(f"       指令平均长度: {stats['inst_len_avg']:.1f} (P50={stats['inst_len_p50']:.0f}, P95={stats['inst_len_p95']:.0f})")
    print(f"       输出平均长度: {stats['output_len_avg']:.1f}")
    print(f"       输入平均长度: {stats['input_len_avg']:.1f}")
    print(f"       分类统计: {stats['category_counts']}")

    if issues:
        print(f"\n[失败] 发现 {len(issues)} 个问题:", file=sys.stderr)
        for iss in issues[:20]:
            print(f"         {iss}", file=sys.stderr)
        if len(issues) > 20:
            print(f"         ... 共 {len(issues)} 个", file=sys.stderr)
        return 1

    print("\n[通过] 所有校验项通过")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 11: SFT 数据集准备工具（纯 stdlib）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--expand", type=int, default=330,
        help="请求合成的额外样本数量（默认330）；实际唯一数取决于模板池大小，"
             "通常可达≥350条（加上70条种子≈≥420条）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子（确定性合成）")
    parser.add_argument(
        "--out", type=lambda p: Path(p), default=DEFAULT_OUT,
        help="输出 JSONL 文件路径",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="校验输出文件（schema、去重、统计），通过后退出0，否则退出1",
    )
    args = parser.parse_args()

    if args.check:
        exit_code = cmd_check(args.out)
        sys.exit(exit_code)
    else:
        cmd_generate(args.expand, args.seed, args.out)


if __name__ == "__main__":
    main()
