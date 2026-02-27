# Probing the Best Leaderboard Public Models

**URL:** https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/668619  
**Author:** Aaron Bornstein (16th in this Competition)  
**Posted:** a month ago  
**Upvotes:** 36

---

## Main Post

I've been digging into the high-scoring baseline models (34+ LB) with a systematic probing framework I developed to understand the strengths and weaknesses of these models. I wanted to share some evidence suggesting we might be seriously overfitting to the public leaderboard.

After running 104 paired perturbation probes, my analysis shows the best ByT5 models are effectively functioning as a sophisticated pattern matchers (~60% translation, ~40% memorization) rather than a general translator. While they handle negation and numbers perfectly, the best public models fail on many isolated vocabulary and often fail to successfully copies novel proper names, hallucinating generic trade sentences around single words like "Disregard that an unclean man…".

This strongly suggests the model is exploiting corpus-specific templates rather than learning core semantics, it's important to note that high scores on the visible 33% of the test set are likely to degrade significantly on the hidden 67% if they are out of domain. Sharing the notebook below hope these probes can help identitfy new techniques for generalizing the models beyond data cleaning tricks.

https://www.kaggle.com/code/aaronbornstein/probing-leader-board-overfitting-34-baseline

---

## Comments (6)

### Musa Peker (30th in this Competition) — a month ago ↑12

This is a brilliant and devastating analysis. It confirms exactly what I've been experiencing in my latest experiments. I want to share a concrete example that validates your "Pattern Matcher vs. Translator" hypothesis.

I analyzed two distinct models:

**Model A (The Parrot):**
- Method: Standard ByT5 with aggressive gap-filling regex.
- Behavior: It hallucinates standard phrases like "The City," "Silver," and "Merchant" to fill gaps. It often repeats n-grams.
- Public LB Score: 34.2

Examples:
```
id,translation
0,"Thus Kanesh colony, say to the of our messengers, every single single single single single single single ... single day."
1,"In the tablet of the City you wrote to me in the tablet of the City. This day whoever receives the silver, Daur or Ewa, will take the colony of my colony."
```

**Model B (The Domain Expert):**
- Method: Reference-aligned training with minimal normalization, focused on semantic accuracy.
- Behavior: It correctly translates specific Old Assyrian trade terms:
  - shaddutum → "Transport tariff" (Instead of just "silver" or "tax")
  - emārum ṣalmum → "Black donkey" (Instead of just "donkey" or "goods")
  - wabartum → "Affiliated trading station" (Instead of leaving it as "Wabartum")
- Public LB Score: 11.8 (!)

Examples:
```
id,translation
0,From the Kanesh colony to a merchant: In accordance with our instructions we have seized us for an expense of black donkey.
1,In accordance with our instructions we have received the silver on behalf of a merchant.
```

The current Public LB metric (BLEU/CHRF) seems to heavily penalize Semantic Fidelity (Model B) while rewarding Structural Conformity (Model A). When Model B translates shaddutum as "transport tariff," it likely gets a 0 score for that n-gram if the reference translation uses a generic term like "tax" or "silver." Meanwhile, Model A gets points for simply outputting the most statistically probable words ("silver", "give", "city"), even if the sentence meaning is hallucinated.

Your probing framework proves that we are optimizing for a metric that measures "Vibes" rather than "Translation." As you suggested, this creates a massive risk for the Private LB (hidden 67%), where out-of-distribution texts will likely break the pattern-matching models (Model A), while the semantically grounded models (Model B) should theoretically perform better. Thank you for providing the tools to diagnose this "Metric Trap."

---

### Aaron Bornstein (Topic Author, 16th) — a month ago ↑3

I agree I'm starting to think that some of the gains from data cleaning are also misleading — they are essentially minimizing the false positive character match rate on the test distribution but not necessarily increasing the quality of the translations.

---

### John Doge — a month ago ↑10

BLEU is simply not suitable for this task. Private LB can also be OOD in many ways, there is no guarantee that a semantically grounded model will perform better under metrics like this. The hosts should consider replacing BLEU with BLEURT - there is still enough time.

---

### Aaron Bornstein (Topic Author) — a month ago ↑0

@deeppast

---

### hongan (26th in this Competition) — a month ago ↑0

Is Model B (the domain expert) a ByT5 model?

---

### Musa Peker (30th in this Competition) — a month ago ↑2

I used a ByT5-based sequence-to-sequence model with a reference-aligned preprocessing strategy. To improve robustness, I applied character-level noise augmentation and lexicon-based augmentation, along with a few additional optimization techniques during training.

| Epoch | Training Loss | Validation Loss | BLEU | CHRF | Geom Mean |
|-------|--------------|-----------------|------|------|-----------|
| 1 | 4.039800 | 3.053655 | 0.308448 | 6.956536 | 1.464831 |
| 2 | 2.566600 | 2.046551 | 0.394575 | 11.933742 | 2.169968 |
| 3 | 2.003100 | 1.728552 | 3.788404 | 17.906485 | 8.236322 |
| … | … | … | … | … | … |
| 23 | 1.350800 | 1.292178 | 28.180715 | 50.800508 | 37.836420 |
| 24 | 1.347100 | 1.290001 | 28.441435 | 51.086752 | 38.117981 |
| 25 | 1.345700 | 1.289753 | 27.886274 | 50.658614 | 37.585635 |

Despite promising offline metrics, the model did not generalize well to the leaderboard evaluation, leading to lower-than-expected scores.

---

### Soham_Deshpande — a month ago ↑2

How can we redesign evaluation metrics to reward semantic fidelity instead of superficial n-gram conformity?

---

### Navneet — a month ago ↑0

High scores on the visible 33%?
