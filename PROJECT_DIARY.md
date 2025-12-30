# 📓 AdVisor Project Diary

> **Purpose:** A living document for any chat session to understand the project state.  
> **Last Updated:** 2025-12-30 11:00 IST

---

## 🎯 Project Goal

Build **AdVisor-V3**, a novel Vision-Language Model for advertisement analysis, suitable for research publication.

---

## 📊 Current Status: `PLANNING COMPLETE → READY FOR IMPLEMENTATION`

### Pipeline Overview

| Phase | Status | Details |
|-------|--------|---------|
| **Data Collection** | ✅ Done | ~50K images collected (Reddit, Flickr, IA scrapers) |
| **Deduplication** | ✅ Done | Perceptual hashing applied |
| **Labeling Schema** | ✅ Done | 15-field JSON format defined |
| **Architecture Design** | ✅ Done | AdVisor-V3 with 3 novel components |
| **Labeling (50K images)** | ⏳ Pending | Use Qwen2.5-VL-72B on Vast.ai |
| **Novel Components** | 🔄 In Progress | Multi-Task Heads ✅ complete |
| **Training** | ⏳ Pending | Awaiting labeled data |

---

## 🏛️ Architecture Decisions (Final)

| Component | Choice | Reasoning |
|-----------|--------|-----------|
| **Teacher (Labeling)** | Qwen2.5-VL-72B | Best OCR (96.4%), great JSON output, cheap (~$2) |
| **Student (Training)** | InternVL2-26B | SOTA open VLM, fits 2×A100, LoRA-friendly |
| **Vision Encoder** | InternViT-6B | 6B params, built into InternVL2 |
| **LLM Backbone** | InternLM2-20B | Built into InternVL2 |
| **LoRA Rank** | 256 | Near full fine-tune quality |
| **Hardware** | 2× A100 80GB (interruptible) | ~$0.50/hr, ~$10-12 total |

See: [`ARCHITECTURE_REASONING.md`](./ARCHITECTURE_REASONING.md) for full details.

---

## 🔬 Novel Components (Paper Contributions)

| # | Component | Status | Priority | Description |
|---|-----------|--------|----------|-------------|
| 1 | **Multi-Task Heads** | ✅ Done | 🥇 First | Separate heads for persuasion, audience, effectiveness |
| 2 | **Persuasion Attention** | ⏳ Not Started | 🥈 Second | Cross-attention focusing on faces, text, products |
| 3 | **OCR Enhancement** | ⏳ Not Started | 🥉 Third | Explicit PaddleOCR branch with gated fusion |

**Recommended order:** Multi-Task Heads → Persuasion Attention → OCR Enhancement

---

## 📁 Key Files & Directories

| Path | Purpose |
|------|---------|
| `data/ads_100k/` | Collected advertisement images |
| `scrapers/` | Reddit, Flickr, IA scraping scripts |
| `labellingproj/` | Labeling scripts for Vast.ai |
| `training/` | Training configs and scripts |
| `ARCHITECTURE_REASONING.md` | Full architecture decision record |
| `model/task_heads.py` | Multi-Task prediction heads (NEW) |
| `model/task_config.py` | Task configuration dataclass (NEW) |

---

## 📝 Recent Activity Log

| Date | Activity |
|------|----------|
| **2025-12-30** | ✅ Enhanced Multi-Task Heads to SOTA (22 tests passing) |
| **2025-12-30** | ✅ Implemented Multi-Task Heads (9 tests passing) |
| **2025-12-29** | Finalized AdVisor-V3 architecture with 3 novel components |
| **2025-12-29** | Defined optimal labeling style (15-field JSON) |
| **2025-12-27** | Completed image collection (~50K), deduplication done |
| **2025-12-26** | Fixed scraper issues, IA standalone working |
| **2025-12-25** | Set up data pipeline with OCR and perceptual hashing |

---

## ⏭️ Next Steps

1. [ ] **Implement Multi-Task Prediction Heads** (`task_heads.py`)
   - PersuasionHead (multi-label classification)
   - AudienceHead (demographics prediction)
   - EffectivenessHead (1-10 regression)

2. [ ] **Run labeling on Vast.ai** (~$2, 2×A100)
   - Use Qwen2.5-VL-72B
   - Generate 50K JSON labels

3. [ ] **Implement Persuasion Attention** (`persuasion_attention.py`)

4. [ ] **Implement OCR Enhancement** (`ocr_module.py`)

5. [ ] **Train AdVisor-V3** on labeled data

---

## 💡 Quick Context for New Chat Sessions

> **TL;DR:** We're building AdVisor, a VLM for ad analysis. Data is collected (50K images). Architecture is designed (InternVL2-26B + 3 novel components). Next: implement Multi-Task Heads, then run labeling, then train.

---

## 🔧 How to Update This Document

After completing any significant work, add an entry to the **Recent Activity Log** and update the relevant **Status** fields. Keep this document concise but complete.
