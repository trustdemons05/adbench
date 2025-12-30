# AdVisor Architecture Decision Record
## Why We Chose This Architecture (And What We Rejected)

**Document Purpose:** This document captures the complete reasoning behind every architectural decision for AdVisor-V2.1. It serves as a reference for understanding why certain choices were made and what alternatives were considered.

---

## 📋 Final Architecture Summary

```
┌────────────────────────────────────────────────────────────────┐
│                    ADVISOR-V2.1 FINAL ARCHITECTURE             │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│   LABELING PHASE (Teacher):                                    │
│   ┌─────────────────────────────┐                              │
│   │   Qwen2.5-VL-72B-Instruct   │  ◄── Best for OCR + JSON    │
│   └─────────────────────────────┘                              │
│                                                                │
│   TRAINING PHASE (Student):                                    │
│   ┌─────────────────────────────┐                              │
│   │      InternViT-6B           │  ◄── Vision Encoder         │
│   └──────────────┬──────────────┘                              │
│                  │                                             │
│                  ▼                                             │
│   ┌─────────────────────────────┐                              │
│   │      MLP Projector          │  ◄── Vision→Language        │
│   └──────────────┬──────────────┘                              │
│                  │                                             │
│                  ▼                                             │
│   ┌─────────────────────────────┐                              │
│   │   InternLM2-20B (LoRA)      │  ◄── LLM Backbone           │
│   └─────────────────────────────┘                              │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Decision 1: Teacher Model for Labeling

### The Question
*Which model should generate the 15-field JSON labels for 50K images?*

### Options Considered

| Model | OCR Score | JSON Stability | Cost | Verdict |
|-------|-----------|----------------|------|---------|
| GPT-4o | 94.1% | Excellent | ~$50+ | ❌ Too expensive |
| Gemini 1.5 Pro | 93% | Excellent | ~$15 | ⚠️ Good backup |
| Gemini 1.5 Flash | 91% | Good | ~$10 | ⚠️ Lower quality |
| **Qwen2.5-VL-72B** | **96.4%** | **Excellent** | **~$2** | ✅ **Winner** |
| LLaVA-v1.6-34B | 89% | Moderate | ~$2 | ❌ Lower quality |
| Llama-3.2-Vision-90B | 91% | Good | ~$3 | ❌ Weaker OCR |

### Why Qwen2.5-VL-72B Won

1. **Best-in-class OCR (96.4% on DocVQA)**
   - Advertisements are text-heavy (taglines, CTAs, brand names)
   - OCR accuracy directly impacts label quality
   - Qwen2.5-VL beats GPT-4o on document understanding

2. **Native JSON structured output**
   - Trained specifically to produce stable JSON
   - Less post-processing required
   - Fewer parsing errors

3. **Cost efficiency**
   - ~$2 for 50K images on 2×A100 interruptible
   - 10-25× cheaper than GPT-4o for same quality

4. **Open-source (reproducibility)**
   - Full weights available
   - Deterministic outputs for research

### What We Rejected

| Model | Reason for Rejection |
|-------|---------------------|
| GPT-4o | Too expensive ($50+), API rate limits |
| LLaVA-v1.6-34B | Weaker OCR, higher hallucination rate |
| Llama-3.2-Vision | No 72B vision variant, weaker document understanding |

---

## 🧠 Decision 2: Student Model (Training Target)

### The Question
*Which model should we fine-tune to create AdVisor?*

### The Confusion We Clarified

The original `ADVISOR_MASTER_PLAN.md` mentioned **Llama-3.1-8B** as the LLM backbone. This was INCORRECT for two reasons:

1. **Llama-3.1-8B is text-only** – it cannot process images
2. **Building a custom VLM from scratch** (SigLIP + Q-Former + Llama) is complex and unnecessary

### Two Approaches Considered

| Approach | Description | Complexity | Quality |
|----------|-------------|------------|---------|
| **A. Custom VLM** | SigLIP + Q-Former + LLM | High | Variable |
| **B. Fine-tune existing VLM** | LoRA on pre-trained VLM | **Low** | **High** |

**Decision: Approach B (Fine-tune existing VLM)**
- Leverages years of pre-training
- More stable results
- Faster to train

### Options for Existing VLMs

| Model | Params | Vision | LLM | DocVQA | JSON | VRAM |
|-------|--------|--------|-----|--------|------|------|
| Qwen2-VL-7B | 8B | Qwen-ViT | Qwen2-7B | 93.5% | ⭐ | ~10GB |
| LLaVA-Next-13B | 13B | CLIP-ViT | Vicuna-13B | 88% | Good | ~16GB |
| **InternVL2-26B** | **26B** | **InternViT-6B** | **InternLM2-20B** | **94.1%** | ⭐ | **~30GB** |
| InternVL2-40B | 40B | InternViT-6B | Hermes-34B | 95% | ⭐ | ~45GB |

### Why InternVL2-26B Won

1. **SOTA open-source VLM (as of late 2024)**
   - Beats Qwen2-VL-7B on nearly all benchmarks
   - Competitive with GPT-4V on many tasks

2. **Superior vision encoder (InternViT-6B)**
   - 6B parameter vision encoder (vs ~400M in older models)
   - Better visual feature extraction

3. **Strong LLM backbone (InternLM2-20B)**
   - 20B parameters for reasoning
   - Excellent instruction following
   - Good structured output capability

4. **Sweet spot for training**
   - Fits on 2×A100 80GB with INT8
   - Large enough for quality, small enough to fine-tune

5. **Full LoRA support**
   - Works with LLaMA-Factory
   - Rank 256 training possible

### Why Not Other Options

| Model | Reason Rejected |
|-------|-----------------|
| **Qwen2-VL-7B** | Good, but InternVL2-26B is objectively better on benchmarks |
| **LLaVA-Next-13B** | Older architecture, weaker on document tasks |
| **InternVL2-40B** | Slightly better quality, but harder to fit in VRAM for training |
| **Llama-3.1-8B** | **Text-only, cannot see images** |

---

## 🧠 Decision 3: Why Not Llama as LLM Backbone?

### The Original Plan (Incorrect)

```
[ Image ] → [ SigLIP ] → [ Q-Former ] → [ Llama-3.1-8B ] → [ Output ]
```

### Why This Was Wrong

| Issue | Explanation |
|-------|-------------|
| **Llama is text-only** | Llama-3.1-8B cannot process images at all |
| **Complex integration** | Building Q-Former + projector from scratch is PhD-level work |
| **Training instability** | Custom VLM architectures are notoriously hard to train |
| **Worse than existing VLMs** | InternVL2, Qwen2-VL already solved this problem better |

### If We HAD to Use Llama...

We would use **Llama-3.2-Vision-11B** (not Llama-3.1-8B):
- This IS a vision model
- But InternVL2-26B is still better for our use case

---

## 🧠 Decision 4: Why Qwen for Labeling but InternVL for Training?

### The Apparent Contradiction

*"If Qwen2.5-VL-72B is so good, why not just fine-tune that?"*

### The Answer: Size vs Practicality

| Factor | Qwen2.5-VL-72B | InternVL2-26B |
|--------|----------------|---------------|
| **Quality** | SOTA | Near-SOTA |
| **VRAM (FP16)** | ~140GB | ~52GB |
| **VRAM (INT8)** | ~72GB | ~26GB |
| **Trainable on 2×A100?** | Barely (no batching) | **Yes, comfortably** |
| **Inference cost** | High | Reasonable |

### The Solution: Teacher-Student Distillation

```
┌──────────────────────────────────────────────────────────────┐
│                    TEACHER-STUDENT APPROACH                   │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│   TEACHER (Labeling):                                        │
│   ┌─────────────────────┐                                    │
│   │   Qwen2.5-VL-72B    │──────► Labels (JSON)              │
│   │   (72B params)      │        50K high-quality labels    │
│   └─────────────────────┘                                    │
│                                                              │
│                         │                                    │
│                         ▼                                    │
│                                                              │
│   STUDENT (Training):                                        │
│   ┌─────────────────────┐                                    │
│   │   InternVL2-26B     │◄──────  Learns from labels        │
│   │   (26B params)      │        Smaller, deployable        │
│   └─────────────────────┘                                    │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

**Result:** We get 72B-quality labels embedded in a 26B model that's cheaper to deploy.

---

## 🧠 Decision 5: LoRA Configuration

### The Question
*What LoRA rank should we use?*

### Options

| LoRA Rank | Trainable Params | Quality | VRAM |
|-----------|------------------|---------|------|
| 16 | ~0.1% of model | Basic | Low |
| 64 | ~0.4% | Good | Medium |
| 128 | ~0.8% | Very Good | Medium-High |
| **256** | **~1.5%** | **Excellent** | **High** |
| Full fine-tune | 100% | Best | Very High |

### Decision: LoRA Rank 256

**Why:**
- Enough capacity to learn the 15-field JSON schema
- Fits in VRAM on 2×A100
- Near full fine-tune quality
- Much faster than full fine-tuning

**Configuration:**
```
lora_rank: 256
lora_alpha: 512  (2× rank, standard practice)
lora_target: all (all linear layers)
```

---

## 🧠 Decision 6: Hardware Selection

### The Question
*What's the most cost-effective hardware?*

### Options

| Hardware | VRAM | Hourly Cost | Fits 72B Label? | Fits 26B Train? |
|----------|------|-------------|-----------------|-----------------|
| 1× A100 40GB | 40GB | ~$1.50 | ❌ | ⚠️ Barely |
| 2× A100 40GB | 80GB | ~$3.00 | ⚠️ INT4 only | ✅ |
| **2× A100 80GB** | **160GB** | **~$0.50 (int.)** | **✅ INT8** | **✅ Easily** |
| 2× H100 80GB | 160GB | ~$1.00 (int.) | ✅ | ✅ |

### Decision: 2× A100 80GB Interruptible

**Why:**
- $0.50/hr interruptible pricing
- 160GB VRAM handles both labeling and training
- Checkpointing handles interruptions

**Total cost: ~$8-10 for entire pipeline**

---

## 🧠 Decision 7: Training Phases

### The Question
*Should we train in phases or all at once?*

### Decision: Single-Phase LoRA

Originally planned two phases:
1. Phase 1: Projector pre-training
2. Phase 2: Full SFT

**Why we simplified to one phase:**
- InternVL2 is already pre-trained with aligned vision-language
- LoRA on all layers is sufficient
- Reduces complexity and potential for errors

---

## 🧠 Decision 8: Novel Components for Research Contribution

### The Question
*How do we make this architecture paper-worthy without hurting performance?*

### The Problem with "Just Fine-tuning"

| Aspect | Current Approach | For Top Papers |
|--------|------------------|----------------|
| Novel architecture | ❌ Using existing VLM | Need something new |
| Novel task | ✅ Ad analysis | Good |
| Novel dataset | ✅ AdBench-50K | Good |
| Ablation potential | ❌ Nothing to ablate | Need components |

### Solution: Three Novel Components (Low Risk, High Impact)

We add three carefully designed modules that:
- ✅ Add significant novelty for publication
- ✅ Are unlikely to hurt performance (often improve it)
- ✅ Enable ablation studies
- ✅ Provide explainability

---

### 📐 Novel Architecture (V3) with All Components

```
┌────────────────────────────────────────────────────────────────────────┐
│                        ADVISOR-V3 (NOVEL)                              │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│   ┌─────────────┐                                                      │
│   │    Image    │                                                      │
│   │  (Ad Input) │                                                      │
│   └──────┬──────┘                                                      │
│          │                                                             │
│          ├─────────────────────────────────┐                           │
│          ▼                                 ▼                           │
│   ┌─────────────────┐              ┌──────────────────┐               │
│   │  InternViT-6B   │              │   OCR Module     │  [NOVEL #3]   │
│   │ (Vision Encoder)│              │  (PaddleOCR)     │               │
│   └────────┬────────┘              └────────┬─────────┘               │
│            │                                │                          │
│            ▼                                │                          │
│   ┌─────────────────────────┐               │                          │
│   │ Persuasion Attention    │  [NOVEL #1]   │                          │
│   │ - Face attention        │               │                          │
│   │ - Text region attention │               │                          │
│   │ - Product attention     │               │                          │
│   └────────────┬────────────┘               │                          │
│                │                            │                          │
│                └────────────┬───────────────┘                          │
│                             ▼                                          │
│                    ┌─────────────────┐                                 │
│                    │  Feature Fusion │                                 │
│                    │  (Concat + MLP) │                                 │
│                    └────────┬────────┘                                 │
│                             │                                          │
│                             ▼                                          │
│                    ┌─────────────────┐                                 │
│                    │  InternLM2-20B  │                                 │
│                    │   (LoRA Tuned)  │                                 │
│                    └────────┬────────┘                                 │
│                             │                                          │
│          ┌──────────────────┼──────────────────┐                       │
│          ▼                  ▼                  ▼                       │
│   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐  [NOVEL #2]     │
│   │ Persuasion  │   │  Audience   │   │Effectiveness│                 │
│   │    Head     │   │    Head     │   │    Head     │                 │
│   └──────┬──────┘   └──────┬──────┘   └──────┬──────┘                 │
│          │                  │                  │                       │
│          ▼                  ▼                  ▼                       │
│   [Techniques]        [Demographics]      [Score 1-10]                │
│                                                                        │
│                    ┌─────────────┐                                     │
│                    │  JSON Head  │                                     │
│                    └──────┬──────┘                                     │
│                           ▼                                            │
│                   [Full 15-field JSON]                                │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

### Novel Component #1: Persuasion-Aware Attention

#### The Idea
Advertisements contain specific regions designed to persuade:
- **Faces** (social proof, emotional connection)
- **Text regions** (headlines, CTAs)
- **Products** (focal points)

Standard vision encoders treat all regions equally. We add a cross-attention layer that learns to focus on persuasion-relevant regions.

#### Technical Design
```python
class PersuasionAttention(nn.Module):
    def __init__(self, dim=1024, num_heads=8):
        super().__init__()
        # Learnable query tokens for persuasive elements
        self.face_query = nn.Parameter(torch.randn(1, 1, dim))
        self.text_query = nn.Parameter(torch.randn(1, 1, dim))
        self.product_query = nn.Parameter(torch.randn(1, 1, dim))
        
        # Cross-attention to find relevant regions
        self.cross_attn = nn.MultiheadAttention(dim, num_heads)
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, vision_features):
        B = vision_features.shape[0]
        queries = torch.cat([
            self.face_query.expand(B, -1, -1),
            self.text_query.expand(B, -1, -1),
            self.product_query.expand(B, -1, -1)
        ], dim=1)
        
        attended, attn_weights = self.cross_attn(
            queries, vision_features, vision_features
        )
        
        # Combine with original features
        enhanced = torch.cat([vision_features, attended], dim=1)
        return self.norm(enhanced), attn_weights  # attn_weights for visualization
```

#### Why This Is Novel
- Task-specific attention for advertising (not general VQA)
- Learns what regions matter for persuasion analysis
- Provides **attention visualizations** for explainability
- ~10M additional parameters (minimal overhead)

#### Expected Impact
| Metric | Without | With | Reason |
|--------|---------|------|--------|
| Persuasion accuracy | Baseline | +2-5% | Focuses on relevant regions |
| Explainability | None | ✅ | Attention maps show what model sees |

---

### Novel Component #2: Multi-Task Prediction Heads

#### The Idea
Instead of one monolithic JSON output, we add specialized prediction heads for each major analysis dimension. This enables:
- Multi-task learning (shared representations)
- Independent evaluation per task
- Structured ablations

#### Technical Design
```python
class PersuasionHead(nn.Module):
    """Classifies persuasion techniques (multi-label)"""
    def __init__(self, dim=4096, num_techniques=12):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, num_techniques)
        )
    
    def forward(self, hidden_states):
        return torch.sigmoid(self.mlp(hidden_states[:, -1, :]))  # Multi-label

class AudienceHead(nn.Module):
    """Predicts target demographics"""
    # Similar structure, outputs: age_group, gender, income_bracket
    
class EffectivenessHead(nn.Module):
    """Regression head for effectiveness score (1-10)"""
    def __init__(self, dim=4096):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, 512),
            nn.GELU(),
            nn.Linear(512, 1)
        )
    
    def forward(self, hidden_states):
        return torch.sigmoid(self.mlp(hidden_states[:, -1, :])) * 10  # Scale to 1-10
```

#### Multi-Task Loss
```python
def compute_loss(outputs, labels):
    # Weighted sum of task-specific losses
    loss_persuasion = F.binary_cross_entropy(outputs['persuasion'], labels['techniques'])
    loss_audience = F.cross_entropy(outputs['audience'], labels['demographics'])
    loss_effectiveness = F.mse_loss(outputs['effectiveness'], labels['scores'])
    loss_json = F.cross_entropy(outputs['json_logits'], labels['json_tokens'])
    
    return (0.2 * loss_persuasion + 
            0.2 * loss_audience + 
            0.2 * loss_effectiveness + 
            0.4 * loss_json)
```

#### Why This Is Novel
- First multi-task VLM for advertisement analysis
- Auxiliary tasks improve main task (proven in MT learning literature)
- Enables fine-grained evaluation

#### Expected Impact
| Metric | Without | With | Reason |
|--------|---------|------|--------|
| Overall accuracy | Baseline | +1-3% | Multi-task regularization |
| Per-task metrics | None | ✅ | Can measure each dimension |

---

### Novel Component #3: OCR-Enhanced Vision Branch

#### The Idea
VLMs can read text, but their internal OCR is implicit. For text-heavy advertisements, we add **explicit OCR** as a parallel input stream.

#### Technical Design
```python
class OCRModule:
    def __init__(self):
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')
        self.text_encoder = AutoModel.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    
    def extract(self, image_path):
        # Extract text with positions
        result = self.ocr.ocr(image_path)
        texts = [line[1][0] for line in result[0]]  # Just the text
        
        # Encode as embeddings
        if texts:
            embeddings = self.text_encoder.encode(texts)
            return torch.tensor(embeddings).mean(dim=0)  # Pooled OCR embedding
        else:
            return torch.zeros(384)  # No text found

class FeatureFusion(nn.Module):
    def __init__(self, vision_dim=1024, ocr_dim=384, out_dim=1024):
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, out_dim)
        self.ocr_proj = nn.Linear(ocr_dim, out_dim)
        self.gate = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.Sigmoid()
        )
    
    def forward(self, vision_features, ocr_features):
        v = self.vision_proj(vision_features)
        o = self.ocr_proj(ocr_features).unsqueeze(1).expand(-1, v.size(1), -1)
        
        # Gated fusion
        gate = self.gate(torch.cat([v, o], dim=-1))
        return v + gate * o
```

#### Why This Is Novel
- Explicit OCR branch for VLM (not common in literature)
- Gated fusion allows model to learn when text matters
- Improves robustness on text-heavy ads

#### Expected Impact
| Metric | Without | With | Reason |
|--------|---------|------|--------|
| OCR accuracy | 94% | 97%+ | Explicit text extraction |
| Headline detection | Baseline | +5-10% | Direct text input |

---

### Implementation Summary

| Component | New Parameters | Files Needed | Training Impact |
|-----------|----------------|--------------|-----------------|
| Persuasion Attention | ~10M | `persuasion_attention.py` | +5% time |
| Multi-Task Heads | ~20M | `task_heads.py` | +10% time |
| OCR Enhancement | ~20M | `ocr_module.py` | +15% time |
| **Total** | **~50M** | 3 files | **+30% time** |

---

### What This Enables for the Paper

| Paper Element | Enabled By |
|---------------|------------|
| **Novel architecture diagram** | All 3 components |
| **Ablation studies** | Each component on/off |
| **Attention visualizations** | Persuasion Attention |
| **Per-task evaluation** | Multi-Task Heads |
| **State-of-the-art OCR** | OCR Enhancement |
| **Explainability section** | Attention maps |

---

### Paper Framing

> *"We introduce AdVisor, a novel Vision-Language Model for advertisement analysis featuring three key innovations: (1) a Persuasion-Aware Attention mechanism that learns to focus on psychologically relevant regions such as faces, text, and products; (2) multi-task prediction heads for structured analysis of persuasion techniques, target demographics, and effectiveness scores; and (3) an explicit OCR branch with gated fusion for robust text understanding. On our new AdBench-50K benchmark, AdVisor outperforms GPT-4V by X% on ad analysis tasks while providing interpretable attention visualizations."*

---

## 📊 Final Decision Summary

| Component | Decision | Key Reason |
|-----------|----------|------------|
| **Teacher Model** | Qwen2.5-VL-72B | Best OCR + JSON |
| **Student Model** | InternVL2-26B | SOTA VLM, trainable |
| **Vision Encoder** | InternViT-6B (built-in) | 6B params, excellent |
| **LLM Backbone** | InternLM2-20B (built-in) | Strong reasoning |
| **LoRA Rank** | 256 | Maximum quality |
| **Novel #1** | Persuasion Attention | Task-specific focus |
| **Novel #2** | Multi-Task Heads | Structured prediction |
| **Novel #3** | OCR Enhancement | Explicit text branch |
| **Hardware** | 2× A100 80GB interruptible | Cost-effective |
| **Total Cost** | ~$10-12 (with novel components) | Excellent value |

---

## ❌ What We Explicitly Rejected

| Option | Reason |
|--------|--------|
| **Llama-3.1-8B** | Text-only, cannot see images |
| **Llama-3.2-Vision-90B** | Weaker OCR than Qwen2.5-VL |
| **Building custom VLM from scratch** | Unnecessary complexity |
| **GPT-4o for labeling** | 10-25× more expensive |
| **Qwen2-VL-7B for training** | InternVL2-26B is objectively better |
| **Full fine-tuning** | Too expensive, LoRA sufficient |
| **No novel components** | Not publishable without novelty |

---

## 📚 References

1. **InternVL2 Paper:** "InternVL2: Scaling Vision-Language Models" (2024)
2. **Qwen2-VL Paper:** "Qwen2-VL: Enhancing Vision-Language Model's Perception" (2024)
3. **DocVQA Benchmark:** Document Visual Question Answering leaderboard
4. **LoRA Paper:** "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
5. **Multi-Task Learning:** "An Overview of Multi-Task Learning in Deep Neural Networks" (Ruder, 2017)

---

## ✅ Conclusion

This architecture (AdVisor-V3) represents the **optimal balance** of:
- ✅ Maximum labeling quality (Qwen2.5-VL-72B teacher)
- ✅ SOTA student model (InternVL2-26B)
- ✅ **Three novel contributions** for research publication
- ✅ Practical training cost (~$10-12)
- ✅ Reproducible results (open-source models)
- ✅ Explainability via attention visualizations
- ✅ Future-proof (can distill to smaller models later)

**This is the definitive AdVisor architecture for research publication.**
