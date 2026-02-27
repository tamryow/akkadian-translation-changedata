# Akkadian Translation Competition - Community Knowledge Synthesis

**URL:** https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/672511  
**Author:** Prayag Patel (394th in this Competition)  
**Posted:** 14 days ago  
**Upvotes:** 33

---

## Main Post

> ⚠️ **Important Context & Transparency:**
> This is a synthesis of community discussions and public notebooks, not original research. I'm currently ranked at 35.1 score and learning from the community myself.
> **Timing Note:** Many insights here are from early-to-mid January discussions. The community's understanding has evolved since then. If you're in the top 50, you probably know more than what's written here.
> **Target Audience:** This consolidation is aimed at competitors who are new to the competition, stuck at baseline scores (30–35), or looking for a starting point before diving deeper.

**What I HAVE tested personally:** AKK-300m failure, bucket batching, length penalty variations, the 35.1 optimization stack.  
**What I'm synthesizing from others:** Training recipes, data quality insights, overfitting analysis.

**Request to Top Competitors:** If anything here is outdated or wrong, please comment! I want this to be accurate and helpful, not misleading.

---

## Purpose of This Post

After weeks of testing, collaboration, and learning from the community, I wanted to consolidate what's actually working (and what's not) to help everyone still pushing for improvements. This is a synthesis of public discussions, shared notebooks, and systematic testing.

**TL;DR:** We're at an interesting inflection point. The public model ceiling is ~35.1, and breaking past it requires either custom training data, novel techniques, or collaboration. Here's what we know.

---

## Current State of the Leaderboard

### The 35.1 Plateau

- 100s of competitors clustered at exactly 35.1
- Why: Everyone using the same model (Assia Benkedia's byt5-akkadian-optimized-34x) with minor variations
- Implication: To break 35.5+, you need something different

### Score Distribution

| Tier | Score Range | Description |
|------|-------------|-------------|
| Top tier | 36.5–38.1 | Likely custom training on private Old Assyrian data |
| Competitive cluster | 35.1–36.4 | Public model + optimizations |
| Copy-paste crowd | 34.9–35.0 | Direct Assia model usage |
| Baseline methods | <34.9 | Older approaches |

**Critical Insight from Aaron Bornstein:** "High scores on the visible 33% of the test set are likely to degrade significantly on the hidden 67% if they are out of domain"

> Public LB (34% of test) ≠ Private LB (66% of test). Conservative, semantically-accurate approaches may outperform pattern-matching models on final evaluation.

---

## Proven Optimization Stack (34.9 → 35.1)

### 1. Base "Model": Assia Benkedia's byt5-akkadian-optimized-34x (34.9)

**IMPORTANT CORRECTION** (Thanks to Musa Peker for catching this): This is actually an **ENSEMBLE** of three models, not a single model:

- `/kaggle/input/byt5-akk-gap-sentence-v4-cp-final` (likely Assia's)
- `/kaggle/input/byt5-akkadian-model`
- `/kaggle/input/byt5-base-big-data2`

Implication: The 34.9 baseline is achieved through ensemble combination, not a single checkpoint. This means:
- Single model ceiling is probably ~33–34
- To beat 35.5, you need either a better base model OR different ensemble components
- The 35.1 "plateau" makes sense — everyone using the same 3-model ensemble + minor optimizations

Credit: Assia Benkedia for the ensemble approach, plus the contributors of the three base models  
Availability: Kaggle dataset `final-byt5`

### 2. Bucket Batching (+0.1)

Credit: Sera Ria Gomes

**What it does:** Groups similar-length samples together in batches  
**Why it works:** Reduces padding waste by 20–40% → model sees less noise

Implementation:

```python
class BucketBatchSampler(Sampler):
    """Groups samples by similar length to minimize padding"""
    def __init__(self, lengths, batch_size, num_buckets=4):
        self.lengths = lengths
        self.batch_size = batch_size
        self.num_buckets = num_buckets
        # Sort indices by length
        sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])
        # Divide into buckets
        bucket_size = len(sorted_indices) // num_buckets
        self.buckets = []
        for i in range(num_buckets):
            start = i * bucket_size
            end = start + bucket_size if i < num_buckets - 1 else len(sorted_indices)
            self.buckets.append(sorted_indices[start:end])

    def __iter__(self):
        for bucket in self.buckets:
            indices = bucket.copy()
            for i in range(0, len(indices), self.batch_size):
                yield indices[i:i + self.batch_size]

    def __len__(self):
        return sum(len(bucket) // self.batch_size for bucket in self.buckets)
```

### 3. Length Penalty = 1.3–1.5 (+0.1)

Credit: manwithacat (discovered optimal range)

**Why it works:** Encourages longer, more complete translations

Testing results:
- 1.3: 35.1 ✅ (conservative)
- 1.5: 35.1 ✅ (also works)
- 1.7: 35.0 ❌ (too aggressive)

### 4. Optimal Configuration

```python
CONFIG = {
    "model": "byt5-akkadian-optimized-34x",
    "num_beams": 8,
    "max_new_tokens": 512,
    "length_penalty": 1.3,  # or 1.5
    "early_stopping": True,
    "batch_size": 8,
    "use_bucket_batching": True,
    "num_buckets": 4
}
```

---

## Novel Technique: MBR Decoding (Untested Potential)

Credit: Hikari_30

**What it does:** Minimum Bayes Risk — generates 20 diverse candidates, scores each against all others using chrF++, selects consensus winner

**Why it could help:**
- Reduces hallucination risk (single beam search can hallucinate)
- Combines diversity (sampling) + quality (beam search)
- No training required — pure inference technique
- Validated in NMT research literature

**Cost:** ~3–4x slower inference  
**Status:** Only 1 person testing it publicly — could improve private LB robustness

Implementation outline:
```python
# Generate 15 diverse candidates (temperature=0.7)
# Generate 5 beam search candidates
# Score each candidate against all others using chrF++
# Select candidate with highest average similarity
```

---

## ❌ Failed Optimizations (Save Your Time!)

### 1. Onomasticon Name Replacement (0.0 gain)
- 5,973 Akkadian→English name mappings
- Expected: +0.5 to +1.0 (host claimed "biggest single improvement")
- Actual: 34.9 → 34.9 (no change)
- Why: Model already outputs English names correctly

### 2. Submission Blending (0.0 gain)
- Attempted: Blend Assia's 34.9 with older 34.6 ensemble
- Result: Assia's model dominated 100%
- Conclusion: Need equal-quality models to blend effectively

### 3. Hyperparameter Tuning via Optuna (Minimal Impact)
Credit: HARUKI HARADA
- Tested 20 combinations on validation set
- Best found: length_penalty=1.788, beams=6 → validation score 25.97
- Baseline: length_penalty=1.5, beams=8 → validation score 25.58
- BUT: They still used baseline for submission (didn't trust Optuna)
- Conclusion: Limited impact (~0.4 max), not worth compute time

### 4. AKK-300m Model (Complete Failure - AVOID!)
Credit: Thalesian/Akkademia Project
- Tested Feb 8, 2026
- Result: Outputs only `<big_gap>` tokens (complete garbage)
- Why it failed:
  - Wrong dialect mix (all Akkadian periods, not Old Assyrian specific)
  - Context window only 64 tokens (vs ByT5's 512)
  - Multi-task confusion (7+ different tasks)
  - Cannot submit: Requires internet to download, not in Kaggle datasets
  - Downloads: 744 in 2 days, but ZERO public successes >35.1
- **Recommendation: Skip this entirely**

### 5. BetterTransformer
- Not accessible in Kaggle environment (deprecated in newer optimum versions)
- Multiple workaround attempts failed
- Stop pursuing

---

## Critical Warnings & Insights

### Data Quality Issues

From Angantyr: 163/1,561 training samples (~10%) have incomplete translations
- Pattern: Long Akkadian → First item only, then "…"
- Example: 66 tokens → "1 talent … …" (3 words)
- Host Confirmation: "By no means an error-free dataset. Many of these databases are worked on by students with little oversight"

### The Overfitting Crisis

From Aaron Bornstein's Systematic Perturbation Testing:
- Top models (34–38 scores) are ~40% pattern matchers, not true translators
- They hallucinate generic trade sentences from corpus templates
- Public LB (34%) ≠ Private LB (67%)
- Implication: Conservative, semantically-accurate models may rank higher on private LB

### The Metric Trap

From Musa Peker — Compared two models:
- "The Parrot" (pattern matcher): 34.2 score, complete nonsense
- "The Domain Expert" (semantic translator): 11.8 score, accurate translations
- Key insight: BLEU/chrF++ rewards n-gram overlap, NOT semantic accuracy
- Quote: "We are optimizing for a metric that measures 'Vibes' rather than 'Translation'"

### Domain Mismatch: EvaCun = ORACC Data

**CRITICAL FINDING:** EvaCun corpus IS the ORACC dataset
- Time Period: Neo-Assyrian (~911–539 BCE)
- Competition: Old Assyrian (~1950–1750 BCE)
- Gap: 1,000 years wrong!
- Host Quote: "Would you include Middle English to train modern English? Probably not."
- **Recommendation: ❌ DO NOT USE for training**

---

## 💻 Working Code: Complete Inference Pipeline

```python
"""
ASSIA'S MODEL + BUCKET BATCHING + OPTIMAL LENGTH PENALTY
Expected Score: 35.1

NOTEBOOK SETUP:
- Accelerator: GPU T4 x2
- Internet: OFF
- Datasets: deep-past-initiative-machine-translation, final-byt5
"""

import re
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "test_path": "/kaggle/input/deep-past-initiative-machine-translation/test.csv",
    "model_path": "/kaggle/input/final-byt5/byt5-akkadian-optimized-34x",
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "max_length": 512,
    "batch_size": 8,
    "num_buckets": 4,
    "generation": {
        "num_beams": 8,
        "max_new_tokens": 512,
        "length_penalty": 1.3,  # or 1.5
        "early_stopping": True
    }
}

# ============================================================
# BUCKET BATCH SAMPLER (SERA'S OPTIMIZATION)
# ============================================================
class BucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, num_buckets=4):
        self.lengths = lengths
        self.batch_size = batch_size
        self.num_buckets = num_buckets
        sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])
        bucket_size = len(sorted_indices) // num_buckets
        self.buckets = []
        for i in range(num_buckets):
            start = i * bucket_size
            end = start + bucket_size if i < num_buckets - 1 else len(sorted_indices)
            self.buckets.append(sorted_indices[start:end])

    def __iter__(self):
        for bucket in self.buckets:
            indices = bucket.copy()
            for i in range(0, len(indices), self.batch_size):
                yield indices[i:i + self.batch_size]

    def __len__(self):
        return sum(len(bucket) // self.batch_size for bucket in self.buckets)

# ============================================================
# PREPROCESSING & POSTPROCESSING
# ============================================================
def preprocess_input(text):
    """Minimal preprocessing for test data"""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'(\.{3,}|…+)', '<big_gap>', text)
    text = re.sub(r'(xx+|\s+x\s+)', '<gap>', text)
    return text

def postprocess_output(text):
    """Clean model output - proven effective stack"""
    if not isinstance(text, str) or not text.strip():
        return ""
    # 1. Normalize ḫ/Ḫ → h/H (test set uses h)
    text = text.replace('ḫ', 'h').replace('Ḫ', 'H')
    # 2. Subscript numbers → regular
    subscript_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    text = text.translate(subscript_map)
    # 3. Normalize gaps in output
    text = re.sub(r'(\[x\]|\(x\)|\bx\b)', '<gap>', text, flags=re.I)
    text = re.sub(r'(\.{3,}|…)', '<big_gap>', text)
    # 4. Remove scribal annotations
    text = re.sub(r'\((fem|plur|pl|sing|\?|!)\.)\)', '', text, flags=re.I)
    # 5. Protect gap markers, remove forbidden chars
    text = text.replace('<gap>', '\x00GAP\x00')
    text = text.replace('<big_gap>', '\x00BIG\x00')
    forbidden = '!?()"—–<>⌈⌋⌊[]+ʾ/;'
    text = text.translate(str.maketrans('', '', forbidden))
    text = text.replace('\x00GAP\x00', ' <gap> ')
    text = text.replace('\x00BIG\x00', ' <big_gap> ')
    # 6. Unicode fractions
    text = re.sub(r'(\d+)\.5\b', r'\1 ½', text)
    text = re.sub(r'(\d+)\.25\b', r'\1 ¼', text)
    text = re.sub(r'(\d+)\.75\b', r'\1 ¾', text)
    # 7. Remove word repetitions
    text = re.sub(r'\b(\w+)(?:\s+\1\b)+', r'\1', text)
    # 8. Final cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ============================================================
# DATASET CLASS
# ============================================================
class AkkadianDataset(Dataset):
    def __init__(self, df):
        self.ids = df['id'].tolist()
        self.texts = [
            "translate Akkadian to English: " + str(t)
            for t in df['transliteration']
        ]
        self.lengths = [len(t.split()) for t in self.texts]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return self.ids[idx], self.texts[idx]

# ============================================================
# MAIN INFERENCE
# ============================================================
print("Loading test data...")
test_df = pd.read_csv(CONFIG['test_path'])
test_df['transliteration'] = test_df['transliteration'].apply(preprocess_input)

print("Loading model...")
model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG['model_path']).to(CONFIG['device']).eval()
tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_path'])

print("Creating dataset with bucket sampling...")
dataset = AkkadianDataset(test_df)
sampler = BucketBatchSampler(dataset.lengths, CONFIG['batch_size'], CONFIG['num_buckets'])

def collate_fn(batch):
    ids = [item[0] for item in batch]
    texts = [item[1] for item in batch]
    encoded = tokenizer(texts, max_length=CONFIG['max_length'],
                        padding=True, truncation=True, return_tensors="pt")
    return ids, encoded

dataloader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn, num_workers=2)

print("Running inference...")
predictions = []
with torch.inference_mode():
    for batch_ids, encoded_inputs in dataloader:
        outputs = model.generate(
            input_ids=encoded_inputs.input_ids.to(CONFIG['device']),
            attention_mask=encoded_inputs.attention_mask.to(CONFIG['device']),
            **CONFIG['generation']
        )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        cleaned = [postprocess_output(text) for text in decoded]
        predictions.extend(zip(batch_ids, cleaned))

# Create submission
submission = pd.DataFrame(predictions, columns=['id', 'translation'])
submission.to_csv('submission.csv', index=False)
print(f"Done! Saved {len(submission)} translations. Expected score: 35.1")
```

---

## 🎯 Strategic Insights For Breaking Past 35.1

You need ONE of these:

**1. Custom Training Data** (3,000–5,000 clean Old Assyrian sentence pairs)
- Top scorers manually extracted from PDFs (40–100+ hours of work)
- Could potentially automate with LLM-assisted extraction

**2. Novel Inference Techniques**
- MBR decoding (Hikari_30's approach — untested by most)
- Ensemble of equal-quality models (not just Assia + older models)

**3. Collaboration**
- Aaron Bornstein climbed from #48 → #24 (his methods work!)
- Combine complementary skills: data processing + inference optimization

### Training Insights (If You Go That Route)

From Jean-Louis Roy (#5) — Validated Recipe:
```python
EPOCHS = 10-15           # NOT 26+
MAX_LENGTH = 512         # NOT 256
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 5e-5
FP16 = False             # Critical - prevents NaN errors
```

From Jack (#2) — CORRECTED (Thanks to hongan for catching this):

✅ What Jack actually does:
- "95% is preprocessing/formatting" — BUT this means CAREFUL MANUAL REVIEW
- Manually reviewed EVERY document in train.csv (where he gained most score)
- Follows recommended formatting guidelines
- Tests different approaches on training data
- Ensures meaning alignment in samples

❌ What Jack does NOT do:
- Keep training data "as is" without review
- Avoid cleaning training data
- Only preprocess test data

Key quote (Feb 2026): "I really started to gain in score when I manually reviewed (briefly — still finding things I've missed) each and every document in the train.csv."

About sentence alignment: "Sentence alignment didn't work for me because my sentences sucked 😭" (This was about HIS implementation, not the approach itself)

Critical insight: "If your formatting is off, especially on translations, nothing else you do will matter since your model isn't matching the desired output format."

From 耶✌:
- Gap preprocessing applied to BOTH columns (transliteration AND translation)
- Sentence alignment from Sentences_Oare_FirstWord_LinNum.csv improved score +0.5
- MAX_LENGTH progression validated: 385 → 475 → 512 (each step +0.2–0.3)

### Safe Data Sources

| Status | Source |
|--------|--------|
| ✅ SAFE TO USE | train.csv (1,561 samples) — Original competition data |
| ✅ SAFE TO USE | Sentences_Oare_FirstWord_LinNum.csv (9,782 alignments) — If verified against first_word matching |
| ⚠️ USE WITH CAUTION | published_texts.csv (7,953 samples) — Transliterations only, unknown time period mix |
| ❌ DO NOT USE | EvaCun Corpus / ORACC Data — Neo-Assyrian (911–539 BCE), 1,000 years wrong! |

### Medal Zone Strategy

| Medal | Score Range | What's Required |
|-------|-------------|-----------------|
| Gold (Top 15) | — | Custom data OR collaboration OR breakthrough technique |
| Silver (Top 50) | 35.1–35.3 | Proven optimization stack |
| (Top 200) | 34.9–35.0 | Public model baseline |

**Key Decision:** Private LB shake-up probability ~60% (per Aaron Bornstein's analysis). Conservative, semantically-accurate approaches may outperform pattern-matching models on final evaluation.

---

## 🙏 Credits & Acknowledgments

Major Contributors (in alphabetical order):

| Contributor | Contribution |
|-------------|-------------|
| Aaron Bornstein | Overfitting analysis, perturbation testing |
| Angantyr | Incomplete translation analysis |
| Assia Benkedia | byt5-akkadian-optimized-34x model (publicly released) |
| HARUKI HARADA | Optuna hyperparameter tuning, chunked beam search |
| Hikari_30 | MBR decoding technique |
| Jack | Preprocessing insights ("95% is preprocessing") |
| Jean-Louis Roy | Validated training recipe |
| manwithacat | Length penalty optimization discovery |
| MPWARE | ḫ/h issue discovery, determinative inconsistency |
| Musa Peker | Metric trap analysis |
| Sera Ria Gomes | Bucket batching optimization |
| Thalesian/Akkademia | AKK-300m model (tested and documented as failed) |
| 耶✌ | Gap preprocessing methodology, sentence alignment |
| Host (DeepPast Initiative) | Hosting this fascinating competition and providing clarifications |

---

## Comments (8)

### Jack (6th in this Competition) — 14 days ago ↑5

I made a lot of mistakes in my preprocessing early on.. I'm not totally sure when that quote is from but it was probably early. I'd still argue 95% of this will be preprocessing/formatting your transliterations/translations.. but, I'd follow the recommended guidelines. Also, sentence alignment didn't work for me because my sentences sucked 😂 If your formatting is off, especially on translations, nothing else you do will matter since your model isn't matching the desired output format. I would start off with minimal changes to the train.csv but you should 100% test different things and ensure meaning is aligned in your samples as well. I really started to gain in score when I manually reviewed (briefly — still finding things I've missed) each and every document in the train.csv.

---

### Musa Peker (30th in this Competition) — 14 days ago ↑3

Great synthesis! This is a very comprehensive summary of the current state of the competition. Thanks for putting this together. I just wanted to add a small technical correction regarding the "Base Model" section (Assia Benkedia's byt5-akkadian-optimized-34x). Upon inspecting the model files and configuration, it appears this is actually an ensemble technique rather than a single model. The code references a list of BASE_MODELS that includes:
- `/kaggle/input/byt5-akk-gap-sentence-v4-cp-final` (Likely Assia's)
- `/kaggle/input/byt5-akkadian-model`
- `/kaggle/input/byt5-base-big-data2`

So, the 34.9+ baseline is achieved by ensembling these public models. It's worth acknowledging that the performance comes from combining the work of multiple contributors/models, not just a single checkpoint.

---

### Prayag Patel (Topic Author, 394th) — 14 days ago ↑1

Thank you for the correction. This is a great info! This also explains why submission blending didn't work for me (I was trying to blend an ensemble with another ensemble)

Quick clarifications:
- Is the ensemble using simple averaging, or weighted voting?
- Do you know if the 3 base models were trained on different data splits, or different approaches?
- Does this mean a well-trained single model could potentially reach around 34 on its own?

Updated the post with this info. Really appreciate this technical detail!

---

### Musa Peker (30th in this Competition) — 14 days ago ↑1

This is not a classic inference-time ensemble; instead, it merges the model weights. The parameters of three different ByT5 checkpoints were averaged using Weighted Parameter Averaging with predefined ratios, producing a single new model.

---

### Prayag Patel (Topic Author, 394th) — 13 days ago ↑0

Thanks so much for the technical details about the ensemble! I updated my post to mention it's weighted parameter averaging (without specific weights or code though). This explains why submission blending didn't work for me (I was trying to ensemble an already-ensembled model with another ensemble). One question if you don't mind: do you know if the 3 base models were trained on different data or just different hyperparameters/random seeds? Trying to figure out if I should be aiming for diversity in training data or diversity in model architecture for my own attempts.

---

### Musa Peker (30th in this Competition) — 6 days ago ↑0

I don't have definitive information on whether these models were trained on different datasets or whether the differences arise from architectural choices, hyperparameters, or random seeds.

---

### hongan (26th in this Competition) — 14 days ago ↑3

Respect the effort. However, I believe many of your quotes and suggestions are not entirely accurate, mainly because they are comments made 2 months ago (!) and I believe we, as a community, have gained a better understanding of the data since then… IMO you need to be prepared to spend many more hours on this task in order to beat the public model and understand why you are doing better, but I could be wrong 😀 And until you have gone through the train data at least once, I would refrain from giving any advice to other people…

---

### Prayag Patel (Topic Author, 394th) — 14 days ago ↑0

Really appreciate the feedback! You're absolutely right that I haven't yet gone through the training data line-by-line myself, many of these insights are from early January discussions (2 months old), and I'm synthesizing community knowledge, not presenting original research. My intent was to consolidate scattered information (added additional context to the post) for people entering the competition now, but I should have been clearer about what I've personally tested vs. what I'm reporting from others.

Quick question: what have you learned in the past 2 months that contradicts or updates the insights here? I'm genuinely curious what the top competitors know now that we didn't know in January. Happy to update the post with newer findings!

---

### Hikari_30 (218th in this Competition) — 13 days ago ↑2

I unintentionally made one of my notebooks public. While it wasn't my initial intention, I would be happy if it could contribute to the community's learning and discussion. Currently, I suspect that the top scores on the Public LB might be overfitting. Therefore, I believe the key to success in this competition — beyond just improving raw model performance — is focusing on robustness. In other words, our goal should be to minimize the "shake" and ensure the model generalizes well to the private data.

P.S. We are looking for teammates! If you are passionate about LLMs or interested in translation tasks, let's team up! Please feel free to reach out. Happy Kaggling!

---

### Jack (6th in this Competition) — 13 days ago ↑2

Currently, I suspect that your scores on the Public LB might be underfitting.
