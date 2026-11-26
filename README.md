# NeuroLens
![alt text](image-1.png)
## 初衷

中学时一段时间沉迷神经科学，后来也参加了Brainbee脑科学竞赛拿下省奖。在全程自学的过程中，解剖无疑是一座大山。记得当时有个题型是判断是哪个部位的fMRI图，参与了什么回路，或者有什么病变。虽然仅靠课余时间没办法学成外科医生般的判断力，但也学了些皮毛。在各种看片子、论文的过程中意识到提取fMRI论文中信息的困难之处。如今终于有了尝试解决这个问题的条件，于是就有了这个demo项目。  
但我原本的目标是做神经科学领域神书：Principles of Neural Science Sixth Edition Eric R Kandel John D Koester的RAG。这本书有上千页，结构复杂，涉及几乎所有神经科学的专业术语、需要大规模的切分，检索难度呈指数级上涨。所以先设计了识别情绪相关的fMRI图像的RAG，并在Deepseek Harness的帮助下配置环境，一步步搭建pipeline。  
在这过程中，我不仅学习了RAG全流程：切分、embedding存到database，召回重排......还再次运用了尘封许久的神经科学知识，似乎回到那个看完命运石之门，梦想着自己将来要成为脑科学家的夏天。


## 核心设计

### 1. 以 figure 为证据单位

每条 figure 记录包含：

```text
figure_id
paper_id
caption
context（正文中引用该图的段落及相邻段落）
ocr_text（图内文字）
panels（panel 裁剪）
image_path
license / metadata
```

稳定的 `figure_id` 让引用、评估和 panel 归属都可追溯，例如：

```text
PMC13046165_fig_3
```

### 2. 混合检索

当前检索由两路组成：

- **BM25**：`caption + context + OCR`
- **SigLIP**：图像与文本的共享向量空间

融合公式：

```text
score = α · minmax(image_score) + (1 − α) · minmax(BM25_score)
```

当前 pilot 使用 `α = 0.1`、`top-5`。图像权重较低是有意的：通用 SigLIP 在科学图表上的 image-only 检索明显弱于文本检索。

### 3. 证据增强

- **JATS context**：从正文中提取引用该 figure 的段落及前后段落
- **OCR**：RapidOCR 提取图内文字和 bbox
- **panel crops**：从 OCR 检测到的 A/B/C 标签裁剪规则网格

### 4. Prompt V3

Prompt V3 的核心约束：

- caption/context 是权威来源；
- 可以用颜色/位置做**大区级**视觉推断：额叶、顶叶、颞叶、枕叶、岛叶、扣带回、皮层下结构、小脑、脑干；
- 不允许仅凭图像推断海马、杏仁核、dlPFC、ACC、MTG 等细分结构；
- 部分支持时，先回答支持的部分，再写：
  `Not supported by the supplied evidence: ...`
- 只有完全无支持时才使用：
  `Insufficient evidence in the current corpus.`
- 每个 claim 必须带精确的 `[FIG:figure_id]` 引用。

### 5. Lobe-level guardrail

模型仍可能违反粒度约束。回答生成后会经过一个确定性的后处理器：

```text
hippocampus / amygdala / PHG → medial temporal lobe
dlPFC / vmPFC / LPFC / IFG / SFG / MFG → frontal lobe
MTG / STG → temporal lobe
IPL / SPL → parietal lobe
ACC / PCC → cingulate cortex
thalamus / basal ganglia / striatum → subcortical structures
```

每次替换都会写入 `guardrail_flags`，并记录该词是否原本出现在 caption/context（`caption_supported`）。Guardrail 只解决**表述粒度**