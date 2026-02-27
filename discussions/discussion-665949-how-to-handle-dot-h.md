# How to Handle Dot h/H?

**Source:** [Kaggle Discussion #665949](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665949)

**Author:** [MPWARE](https://www.kaggle.com/mpware) (23rd in this Competition) · Posted 2 months ago · 9 upvotes

---

Hi all,

Transliteration normalization is a challenge both train set and test set. I'm entering an endless loop with ḫ and Ḫ 😁

**Situation:**
- Test set contains **h** and **H** but NOT ḫ nor Ḫ
- Train set (train.csv, same for published_text.csv) contains **zero h nor H** but many **ḫ** and **Ḫ**

## Options for Handling

1. Convert all ḫ / Ḫ into h / H in train set, no changes on test set.
2. Keep ḫ / Ḫ in train set, convert h / H to ḫ / Ḫ in test set.
3. Try also variants reported below in test set:

```python
# H variants
"h,": "ḫ",
"H,": "Ḫ",
".h": "ḫ",
".H": "Ḫ",
"hh": "ḫ",
"HH": "Ḫ",
```

Any feedback on these approaches or others are welcome.

@deeppast Does your normalization function convert any ḫ or Ḫ to h / H? Is it possible in Akkadian transliteration to have h / H that are not ḫ / Ḫ?

---

## Comments (5 + 3 more)

### nofreewill42 · 1687th · Posted a month ago · 1 upvote

"We know that test set contains h and H but not ḫ nor Ḫ" wait what? is this true?

---

### emoji_people耶✌ · 16th · Posted a month ago · 1 upvote

Maybe, At least the characters published by the organizer do not show ḫ and Ḫ there.

---

### MPWARE (Topic Author) · 23rd · Posted a month ago · 0 votes

I hope, the allowed chars list has been provided by organizer.

---

### Anil Ozturk · 707th · Posted 2 months ago · 1 upvote

well well well 😄 have you tried any of these options?

---

### MPWARE (Topic Author) · 23rd · Posted 2 months ago · 1 upvote

I'm trying all these but no real changes:

| Approach | LB |
|----------|-----|
| Baseline: Keep ḫ / Ḫ in train set, no change on test set | LB=34.0 |
| Baseline: Keep ḫ / Ḫ in train set, option #3 (H variants) on test set | LB=34.0+ |
| Baseline: Keep ḫ / Ḫ in train set, option #3 (H variants) + convert remaining h / H to ḫ / Ḫ in test set | LB=34.0- |
| Baseline: Keep ḫ / Ḫ in train set, convert h / H to ḫ / Ḫ in test set | LB=34.0-- |
| Retrain: Convert all ḫ / Ḫ into h / H in train set, no changes on test set | LB=33.5 |

Last one sounds interesting but I believe it loses information because LB drops a bit. I think there is no "plain h" in the Akkadian language. Experiment #2 with the H variant alone looks better but we would need to know if the transliteration normalization converts Ḫ into .H or H, or H @deeppast?

---

### MPWARE (Topic Author) · 23rd · Posted 2 months ago · 0 votes

@deeppast Any information about your dot h/H transliteration normalization would help. Let us know if you can provide it. Thanks a lot.

> *(3 more replies)*

> **Note:** From the "Compiled Discussions" thread, Jack (6th place) confirmed the answer: **Replace ḫ / Ḫ with h / H**.
