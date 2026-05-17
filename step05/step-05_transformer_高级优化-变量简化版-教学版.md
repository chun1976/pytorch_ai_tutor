# Transformer 教学版（变量流向图版）

> 目标读者：孩子 / 中学生 / 初学者  
> 教学目标：**看图就能讲流程，不背公式**

---

## 第 1 节：Attention 在做什么？（整体变量流向）

```mermaid
flowchart LR
    Q[Q 查询] --> S
    K[K 键] --> S
    S[相似度
Q·Kᵀ] --> P
    P[Softmax
重要性] --> O
    V[V 内容] --> O
    O[输出 O]
```

**给学生讲的话：**
- Q：我想找什么？
- K：我能提供什么？
- Softmax：谁更重要？
- V：把重要的信息加权拿出来

---

## 第 2 节：为什么 Attention 会“吃显存”？

```mermaid
flowchart TB
    Q --> S
    K --> S
    S[相似度表
N×N] --> P
    P[注意力矩阵
N×N] --> Boom[显存爆炸]
```

**教学要点：**
- 序列一长，中间那张“关系表”就巨大
- 问题不在计算，而在 **存不下**

---

## 第 3 节：FlashAttention 的核心想法

```mermaid
flowchart LR
    Q --> Block
    K --> Block
    V --> Block

    Block[分块算
算完就用] --> O
    O[直接累积输出]
```

**给学生的直觉解释：**
- 不再做完整表格
- 一小块一小块算
- 算完马上用，不留垃圾

---

## 第 4 节：FlashAttention 的变量流向（m / l / O）

```mermaid
flowchart TB
    In[当前块输入] --> M[m 最大值]
    In --> L[l 归一化]
    In --> O1[局部输出]

    M --> Merge
    L --> Merge
    O1 --> Merge

    Merge[合并到
全局 O] --> O2[最终输出]
```

**只让学生记住这句话：**
> FlashAttention 只记三样东西：最大值、比例、结果。

---

## 第 5 节：位置是什么问题？

```mermaid
flowchart LR
    A[我] --> B[你]
    B --> C[他]
```

**老师讲解：**
- 语言里，顺序很重要
- “我打你”和“你打我”完全不同

---

## 第 6 节：RoPE 在变量上做了什么？

```mermaid
flowchart LR
    X[x 向量] --> Split
    Split --> X1[x₁]
    Split --> X2[x₂]

    X1 --> Rot
    X2 --> Rot

    Rot[按位置旋转] --> XR[新向量]
```

**给孩子的说法：**
- 不给位置编号
- 用“转了多少角度”表示位置

---

## 第 7 节：绝对位置编码 vs RoPE（对比图）

```mermaid
flowchart LR
    Abs[编号法] --> Add[加到向量]
    Add --> Old[老方法]

    Rope[旋转法] --> Turn[旋转向量]
    Turn --> New[RoPE]
```

**一句话记忆：**
- 老方法：你是第几个
- RoPE：你和我差多远

---

## 终极复述（学生能背下来就算学会）

> Attention：比重要性，挑信息  
> FlashAttention：边算边用，不存大表  
> RoPE：用旋转记住顺序

老师只要围着这些图讲，  
**学生一定不会迷路。**

