# NeuroLens 架构

![NeuroLens 架构](architecture.png)

## 三个区域

### 01 离线：证据库与索引

```text
PMC JATS XML ──→ JATS 解析 + context ──┐
PMC S3 图片 ──→ OCR + panel crops ────┤
                                         ├─→ Figure 清单
                                         │     ├─→ SigLIP 索引
                                         │     └─→ BM25 索引
  独立人工标注 ──→ 15 题 + gold figure ──┘
```

### 02 在线：检索、生成、守卫

```text
用户问题
  → BM25 + SigLIP
  → Hybrid top-5
  → Evidence package
  → Qwen3-VL-Plus + Prompt V3
  → Lobe-level guardrail
  → Answer + citations + refusal
```

### 03 评估：三类证据

- A：自动指标 + 覆盖率
- B：Oracle 诊断（gold figure 直达 VLM）
- C：人工评审（correctness / citation support）

## 相关文件

- 静态图：[architecture.png](architecture.png)
- 矢量图：[architecture.svg](architecture.svg)
- 当前交互版：[architecture.html](architecture.html)

## 当前边界

- 6 篇论文 / 34 条 figure / 23 张脑图 / 15 道题
- context 34/34，OCR 34/34，panel 5/34
- 评估仍以自动指标为主，答案正确性等待人工评审
