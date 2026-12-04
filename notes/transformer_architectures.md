# Transformer 的三种架构：Encoder-only、Decoder-only 与 Encoder–Decoder

> 说明：题目中的第三种写成了“Encoder–Encoder”。这里按 Transformer 三大经典分类中的 **Encoder–Decoder（编码器—解码器）**讲解；“Encoder–Encoder”不是这里通常所指的独立架构类别。

## 一句话总览

- **Encoder-only**：把完整输入一次性读懂，输出标签、向量或每个 token 的表示。代表模型是 BERT。
- **Decoder-only**：根据已有内容预测下一个 token，再把新 token 接回去，循环生成。代表模型是 GPT、LLaMA。
- **Encoder–Decoder**：Encoder 负责读懂完整输入，Decoder 参考输入并逐 token 生成输出。代表模型是 T5、BART。

可以把它们想象成三种工作岗位：

| 架构 | 类比 | 主要工作 |
|---|---|---|
| Encoder-only | 阅读理解员 | 读完整篇文章，然后分类、标注或提取信息 |
| Decoder-only | 续写作者 | 看着已经写出的内容，不断写出下一个 token |
| Encoder–Decoder | 翻译员 | 一位读懂原文，另一位看着原文逐字写译文 |

**本项目的 `main.py` 属于 Decoder-only。**

## 一张图看懂三种 Transformer 架构

```mermaid
flowchart LR
    subgraph E["Encoder-only：理解完整输入"]
        direction TB
        E1["完整输入文本"] --> E2["Encoder 块 × N<br/>双向自注意力 + FFN"]
        E2 --> E3["每个 token 的上下文表示"]
        E3 --> E4["分类 / 标注 / 检索向量"]
    end

    subgraph D["Decoder-only：从左到右生成"]
        direction TB
        D1["已有 token 前缀"] --> D2["Decoder 块 × N<br/>因果自注意力 + FFN"]
        D2 --> D3["LM Head"]
        D3 --> D4["下一个 token"]
        D4 -. "追加到前缀，继续生成" .-> D1
    end

    subgraph ED["Encoder–Decoder：读取源序列，生成目标序列"]
        direction TB
        S1["完整源输入"] --> S2["Encoder 块 × N<br/>双向自注意力 + FFN"]
        S2 --> S3["源序列表示"]
        T1["目标前缀"] --> T2
        subgraph ED_D["Decoder 块 × N"]
            direction TB
            T2["因果自注意力"] -->|"Q"| T3["交叉注意力"]
            T3 --> T4["FFN"]
        end
        S3 -->|"全部源位置的 K、V"| T3
        T4 --> T5["LM Head"]
        T5 --> T6["下一个目标 token"]
        T6 -. "追加到目标前缀" .-> T1
    end
```

**读图时只看两个问题：**

1. 每个 token 能看到哪些位置？是全部输入，还是只有当前位置及之前？
2. 是否有一个独立 Encoder，通过交叉注意力把源序列的 K、V 交给 Decoder？

> **最关键的区别：**Encoder–Decoder 的 Decoder 比 Decoder-only 多了“读取 Encoder 输出的交叉注意力”。Decoder-only 没有独立 Encoder，也没有这种交叉注意力。

## 本项目的 Decoder-only 数据流

下面就是 `main.py` 中模型的主计算流程（为便于阅读，省略 Dropout）：

```mermaid
flowchart LR
    A["Token IDs"] --> B["Token Embedding"]
    B --> C
    subgraph BLOCK["Transformer Block × N"]
        direction TB
        C["RMSNorm"] --> D["多头因果自注意力<br/>Q、K、V + RoPE<br/>未来位置掩码为 -∞"]
        D --> E["残差相加<br/>x + Attention(Norm(x))"]
        E --> F["RMSNorm"]
        F --> G["SwiGLU 前馈网络"]
        G --> H["残差相加<br/>x + FFN(Norm(x))"]
    end
    H --> I["最终 RMSNorm"]
    I --> J["LM Head<br/>与 Token Embedding 共享权重"]
    J --> K["每个位置的词表 Logits"]
    K --> L["训练：与错开一位的目标<br/>计算交叉熵损失"]
    K --> M["生成：取最后位置<br/>采样下一个 token"]
```

对应代码：

- 因果掩码：`main.py:51-54`、`main.py:104-107`
- RoPE 作用于 Q、K：`main.py:96-103`
- Pre-Norm、残差与 SwiGLU：`main.py:118-129`
- 最终归一化、LM Head 与损失：`main.py:174-188`
- 逐 token 生成：`main.py:193-215`

默认配置是 **4 层、256 维、4 个注意力头、最长 128 token**，见 `main.py:134-140`。

---

## 1. 先认识共同的“积木”

三种架构不是三套完全不同的技术。它们都由相似的 Transformer 组件构成：

```text
Token 嵌入
自注意力（Self-Attention）
前馈网络（FFN）
残差连接（Residual Connection）
归一化（Normalization）
位置编码（Positional Encoding）
```

真正需要抓住的区别是：

1. **注意力允许看哪些位置？**
2. **模型用什么任务训练？**
3. **最终输出是怎样产生的？**

其中，自注意力是同一个序列内部交换信息：Q、K、V 都来自这个序列。后文还会看到 Encoder–Decoder 的交叉注意力，它的 Q 和 K/V 来自不同序列。

---

## 2. Encoder-only：读懂完整输入

### 2.1 结构图

```mermaid
flowchart LR
    A["完整输入文本"] --> B["Token 嵌入 + 位置信息"]
    B --> C["Encoder 块 × N<br/>双向自注意力 + FFN"]
    C --> D["所有 token 的上下文表示"]
    D --> E["分类头<br/>情感、主题等"]
    D --> F["Token 分类头<br/>命名实体识别等"]
    D --> G["向量表示<br/>检索、语义相似度等"]
```

### 2.2 什么叫“双向注意力”？

对于完整输入：

```text
The   cat   sat   on   the   mat
                ↑
              当前词
```

处理 `sat` 时，模型既能参考左边的 `The cat`，也能参考右边的 `on the mat`。这就是**双向**：每个位置都能利用完整输入中左右两边的信息，而不是把句子正着、倒着各生成一遍。

例如：

```text
小明没有赶上公交车，因为他起床晚了。
```

要理解“他”指谁，模型可以同时利用“他”前面的“小明”和后面的“起床晚了”。

### 2.3 典型训练方式：掩码语言模型

BERT 的经典预训练任务是 **Masked Language Modeling（MLM，掩码语言建模）**：遮住部分 token，让模型根据左右上下文猜回来。

```text
原句：  The cat sat on the mat
输入：  The cat [MASK] on the mat
目标：  sat
```

预测 `[MASK]` 时，后面的 `on the mat` 也是已知输入，因此可以使用。

预训练之后，通常再接一个较小的任务头并微调：

- 文本分类：用一个句子级表示预测类别。
- 命名实体识别：为每个 token 预测“人名、地名、机构名”等标签。
- 抽取式问答：预测答案在原文中的开始和结束位置。
- 语义检索：把文本变成向量，再计算向量之间的相似度。

### 2.4 擅长什么，不擅长什么？

**擅长：**输入已经完整存在，目标是理解、分类、标注或提取信息的任务。

**局限：**它本身不是为标准自回归文本生成设计的，通常不直接用来聊天、写故事或连续生成代码。可以通过迭代遮罩等方式生成文本，但那不是 BERT 的典型用法，也不等于 GPT 式的逐 token 生成。

**代表模型：**BERT、RoBERTa、DeBERTa。

---

## 3. Decoder-only：不断预测下一个 token

### 3.1 结构图

```mermaid
flowchart LR
    A["已有 token 序列"] --> B["Token 嵌入 + 位置信息"]
    B --> C["Decoder 块 × N<br/>因果自注意力 + FFN"]
    C --> D["LM Head"]
    D --> E["下一个 token 的概率分布"]
    E --> F["选出一个新 token"]
    F -. "追加到序列末尾，进入下一轮" .-> A
```

### 3.2 什么叫“因果注意力”？

假设当前序列是：

```text
The   cat   sat   on   the
```

各位置能看到的范围如下，`✓` 表示“可以关注”：

| 当前位置（Query） | The | cat | sat | on | the |
|---|:---:|:---:|:---:|:---:|:---:|
| The | ✓ |  |  |  |  |
| cat | ✓ | ✓ |  |  |  |
| sat | ✓ | ✓ | ✓ |  |  |
| on | ✓ | ✓ | ✓ | ✓ |  |
| the | ✓ | ✓ | ✓ | ✓ | ✓ |

每个位置只能看到**自己和之前的 token**，不能看到后面的 token。这个下三角结构由**因果掩码（Causal Mask）**实现。

“因果”在这里的意思是：生成第 `t` 个 token 时，只能依赖已经存在的内容，不能依赖未来。

### 3.3 训练：所有位置一起学“猜下一个”

典型训练目标是 **Next Token Prediction（下一个 token 预测）**：

```text
输入：  The   cat   sat   on    the
目标：  cat   sat   on    the   mat
```

也就是：

```text
看到 The                 → 预测 cat
看到 The cat             → 预测 sat
看到 The cat sat         → 预测 on
看到 The cat sat on      → 预测 the
看到 The cat sat on the  → 预测 mat
```

训练时可以把整段输入一次性送入模型，在所有位置并行计算损失；因果掩码会阻止每个位置偷看答案。虽然训练计算可以并行，**概率依赖关系仍然是自回归的**。

这里也使用了 **Teacher Forcing（教师强制）**：计算某个位置的目标时，输入中使用真实的前文，而不是使用模型上一步可能猜错的前文。

### 3.4 生成：一个接一个地写

```text
输入：小猫坐在
  → 预测“垫”
序列：小猫坐在垫
  → 预测“子”
序列：小猫坐在垫子
  → 继续预测……
```

每次生成的新 token 都会成为下一次预测的上下文。Temperature、top-k、top-p 等方法只决定怎样从概率分布里选 token，不改变这种自回归过程。

### 3.5 擅长什么，不擅长什么？

**擅长：**开放式文本生成、对话、代码续写，以及把翻译、摘要、问答等任务写成文本生成任务。

**局限：**每个位置的表示只能直接融合左侧上下文；生成通常逐 token 串行进行，后续 token 依赖前面的结果。在长序列上，注意力和缓存也会带来计算、显存开销。

**代表模型：**GPT 系列、LLaMA、Mistral、Qwen。

---

## 4. Encoder–Decoder：一边读输入，一边写输出

### 4.1 结构图

```mermaid
flowchart LR
    subgraph ENC["Encoder：理解完整输入"]
        A["源文本"] --> B["Token 嵌入 + 位置信息"]
        B --> C["Encoder 块 × N<br/>双向自注意力 + FFN"]
        C --> D["源序列的上下文表示"]
    end

    subgraph DEC["Decoder：生成目标序列"]
        E["开始标记 + 已生成的目标 token"] --> F["目标 Token 嵌入"]
        F --> G["因果自注意力<br/>只看目标序列的过去"]
        G --> H["交叉注意力<br/>读取 Encoder 输出"]
        H --> I["FFN"]
        I --> J["LM Head：预测下一个目标 token"]
    end

    D -->|"所有源位置的 K、V"| H
    J -. "新 token 加入目标序列" .-> E
```

这里有三条信息通路：

1. **Encoder 的双向自注意力**：充分理解完整源文本。
2. **Decoder 的因果自注意力**：保证目标文本按从左到右的顺序生成。
3. **Decoder 的交叉注意力（Cross-Attention）**：让目标生成过程直接读取源文本。

### 4.2 交叉注意力是哪里“交叉”？

普通自注意力中：

```text
Q、K、V ← 同一个序列
```

Encoder–Decoder 的交叉注意力中：

```text
Q     ← Decoder 当前的目标序列表示：我想找什么信息？
K、V  ← Encoder 的全部源序列表示：原文哪里包含这些信息？
```

因此，Decoder 每生成一个目标 token，都能从完整源输入中找出相关内容。例如写中文译文的某个词时，可以直接关注对应的英文原文，而不必把原文重新生成一遍。

### 4.3 训练：条件化的下一个 token 预测

以翻译为例：

```text
Encoder 输入：The cat sat on the mat

Decoder 训练输入：<start> 小猫 坐在 垫子 上
Decoder 训练目标：       小猫 坐在 垫子 上   <end>
```

模型学习的是：

```text
P(目标 token | 完整源文本, 已经生成的目标前缀)
```

训练目标序列时同样使用因果掩码和 Teacher Forcing。Encoder 可以并行处理完整源文本，Decoder 也能在训练中并行计算各目标位置的损失；实际生成目标文本时仍通常逐 token 进行。

### 4.4 输入和输出可以不一样长

Encoder 和 Decoder 分工明确，所以源序列与目标序列不需要等长：

```text
长文章 → 短摘要
英文   → 中文
问题   → 答案
语音帧 → 文字
```

### 4.5 擅长什么，不擅长什么？

**擅长：**输入到输出的序列转换，例如机器翻译、摘要和语音识别。源输入由 Encoder 专门编码，Decoder 可以通过交叉注意力反复读取。

**代价：**需要维护两组堆叠层以及它们之间的交叉注意力，结构和数据流比 Decoder-only 更复杂。它并不天然在所有任务上都优于 Decoder-only，实际选择还取决于数据、模型规模、延迟和部署成本。

**代表模型：**原始 Transformer、T5、BART。

---

## 5. 三种架构的注意力对比

| 架构 | 自注意力能看到哪里 | 是否有交叉注意力 | 信息流向 |
|---|---|---|---|
| Encoder-only | 完整输入的所有位置 | 通常没有 | 完整输入 → 上下文表示 |
| Decoder-only | 当前位置及之前的位置 | 没有 | 已有 token → 下一个 token |
| Encoder–Decoder | Encoder 看完整输入；Decoder 只看目标前缀 | **有** | 完整源输入 + 目标前缀 → 下一个目标 token |

> 注意：“双向”与“因果”描述的是**注意力可见范围**，不是模型能不能翻译或摘要。Decoder-only 也能翻译和摘要，只是它把源文本和生成结果放进同一个自回归序列中。

---

## 6. 同一个翻译任务，三种架构怎样处理？

任务：把 `The cat sat on the mat` 翻译成中文。

### Encoder-only

```text
完整英文输入 → 英文上下文表示 → 分类/标注/抽取任务头
```

它适合理解或标注英文，但若直接输出一段变长中文译文，就需要额外设计专门的生成机制，不是其典型用法。

### Decoder-only

```text
输入：把下面的英文翻译成中文：The cat sat on the mat\n译文：
输出：小猫坐在垫子上。
```

指令、原文和译文都处于同一个 token 序列中。模型先理解提示词，再继续生成译文。

### Encoder–Decoder

```text
Encoder 输入：The cat sat on the mat
                  ↓ 双向编码
Decoder 输入：<start> 已生成的中文前缀
                  ↓ 因果自注意力 + 对英文的交叉注意力
Decoder 输出：小猫坐在垫子上。
```

所以，**任务名称不能单独决定架构**；关键是模型怎样组织输入、注意力和输出。

---

## 7. 本项目为什么属于 Decoder-only？

本项目的 [`main.py`](../main.py) 只有一个 `GPT` 模型和一摞 `TransformerBlock`，没有独立 Encoder：

- `main.py:51-54` 用 `torch.tril` 创建下三角因果掩码。
- `main.py:104-107` 将被掩码位置的注意力分数设为负无穷，Softmax 后这些位置的权重变成 0。
- `main.py:118-129` 的每个块只有“自注意力 + FFN”，没有读取另一个 Encoder 的交叉注意力。
- `main.py:174-188` 输出词表 logits，并用错开一位的目标计算交叉熵损失。
- `main.py:193-215` 每次取最后位置的 logits，采样下一个 token，再拼回输入。

核心流程是：

```mermaid
flowchart TD
    A["Token 嵌入"] --> B["RMSNorm"]
    B --> C["带因果掩码的多头自注意力"]
    C --> D["残差连接"]
    D --> E["RMSNorm"]
    E --> F["SwiGLU 前馈网络"]
    F --> G["残差连接"]
    G --> H["重复 N 个块"]
    H --> I["最终 RMSNorm"]
    I --> J["LM Head：预测下一个 token"]
```

RoPE、RMSNorm、SwiGLU 和 Pre-Norm 让这个模型带有 LLaMA 风格，但它们属于具体组件选择；**决定它属于 Decoder-only 的核心，是单一解码器堆叠、因果自注意力和下一个 token 预测。**

---

## 8. 怎么选择？

```mermaid
flowchart TD
    A["你的任务主要需要什么？"] --> B["理解完整输入，输出标签、向量或答案位置"]
    A --> C["通用生成、对话、续写或代码生成"]
    A --> D["明确的源序列到目标序列转换"]
    B --> E["优先考虑 Encoder-only<br/>例如 BERT 类模型"]
    C --> F["优先考虑 Decoder-only<br/>例如 GPT、LLaMA 类模型"]
    D --> G["可考虑 Encoder–Decoder<br/>例如 T5、BART"]
    D --> H["也可以把任务写成提示词<br/>交给 Decoder-only 生成"]
```

这不是效果排行榜。三种架构解决的问题和工程取舍不同，最终应结合数据、训练目标、质量和部署成本判断。

---

## 9. 最容易混淆的几点

### “Decoder-only 里的 Decoder”不等于“原始 Transformer 的完整 Decoder”

原始 Transformer 的 Decoder 通常包含：

```text
因果自注意力 → 交叉注意力 → FFN
```

GPT 式 Decoder-only 没有独立 Encoder，因此也没有读取 Encoder 输出的交叉注意力，核心是：

```text
因果自注意力 → FFN
```

### “Decoder-only 不能双向看”不等于“生成时看不到完整提示词”

生成下一个 token 时，最后位置可以关注提示词中它之前的所有 token，因此能利用完整提示词；只是提示词内部的每个位置没有同时融合自己右侧的信息。

### “训练时逐 token”不等于“所有计算只能逐个做”

Decoder-only 和 Encoder–Decoder 的 Decoder 都可以通过 Teacher Forcing 在训练中并行计算多个目标位置；自回归主要体现在概率依赖和实际生成过程。

### “Encoder-only 用于理解”不等于“其他架构没有理解能力”

生成模型也需要理解输入。这里的“理解类任务”是指主要交付分类、标注、向量或抽取结果，而不是开放式生成。

---

## 10. 最后记住这三句话

1. **Encoder-only：完整输入，双向理解，输出表示或判断。**
2. **Decoder-only：因果注意力，预测下一个 token，循环生成。**
3. **Encoder–Decoder：双向 Encoder 读源文本，因果 Decoder 写目标文本，交叉注意力连接两者。**
