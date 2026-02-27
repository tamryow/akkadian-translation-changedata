# Two Practical Stumbling Blocks in Akkadian → English MT (and How to Address Them)

**Source:** [Kaggle Discussion #665209](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665209)

**Author:** [Adam Anderson](https://www.kaggle.com/deeppast) (Competition Host) · Posted 2 months ago · 61 upvotes

**Last updated:** 2/18/26

---

Based on recent experiments and discussions with several participants, I want to share a set of observations about what appear to be the primary bottlenecks in this competition. These are not model-architecture issues per se, but data- and representation-level issues that strongly affect downstream training, evaluation, and reinforcement learning. After multiple iterations, debugging sessions, and failed-but-informative experiments, two main stumbling blocks consistently emerge:

1. Named entities (personal names, place names, divine names)
2. Inconsistent ASCII / transliteration formats across Akkadian datasets

Both issues disproportionately affect tokenization, alignment, and reward stability, and in practice they limit performance more than model size or optimizer choice.

## 1. Named Entities Are a Dominant Source of Error

Personal names, geographic names, and divine names behave very differently from ordinary lexical items:
- They are often transliterated inconsistently across editions.
- They frequently preserve older orthographic conventions.
- They are semantically opaque to the model unless explicitly supported.

In experiments, many otherwise reasonable translations fail almost entirely because a name is mangled, dropped, or hallucinated. This affects not only final accuracy but also reward-based methods, where small orthographic deviations can collapse a sentence-level score.

To address this, I have prepared an **onomasticon** (a curated list of names and attested spellings), which I will share as supplemental data. Participants may find it useful to: add it as a lookup or constraint layer, bias decoding for known names, or use it for post-generation repair. Even partial normalization of named entities tends to improve both perceived translation quality and metric stability.

## 2. Transliteration Format Normalization Is Not Optional

A second, and often underestimated, issue is ASCII-format variation in Akkadian transliteration. Different corpora encode the same underlying text using different conventions, many of which are not interchangeable without loss.

**Key example:** One approach converted diacritics into ASCII sequences (e.g., š → sz, ú → u2, etc.) before training. This is a reasonable instinct, but in this case it was done in the wrong direction: the evaluation data already contains diacritics, and reducing the alphabet removed distinctions that are semantically meaningful in Akkadian.

For example, the evaluation data expects forms like:
- `i-ṣí-ba-at` rather than `i-Si₂-ba-at`
- `KÙ-pì-a` rather than `KU₃-pi₃-a`
- `KIŠIB` rather than `KISZIB`

The key takeaway is that the competition data uses an extended alphabet by design, and collapsing it into ASCII can degrade both meaning and alignment. While this increases tokenization difficulty, **preserving distinctions such as s / ṣ / š and t / ṭ is preferable to losing them.**

**Recommended strategy:** keep diacritics, convert ASCII substitutes (e.g., sz) into diacritics, and normalize everything toward the format used in the training and evaluation sets.

## Gaps, Damage Markers, and Parallel Alignment [Update: 2/18/26]

Another recurring source of confusion concerns damaged text and gap markers in the data:
- **`x`** represents a single broken sign
- sequences like **`x x x x`** or **`...`** represent a larger lacuna

For modeling purposes:
- All breaks reduced to a single marker: **`<gap>`**
- The tag for **`<big_gap>`** was removed from the train and test (and other transliterations)
- Multiple sequential gaps deduplicated (e.g. `<gap> <gap>`, `<gap>-<gap>`, etc.)

Ideally, gap markers would be parallelized between transliteration and translation whenever possible. However, this was not completely accomplished, as the translation we had access to did not pay strict attention to the gaps. **This will be an aspect of the challenge in which a significant advantage will remain for those who have controlled for this data.**

If a large gap appears in one side but not the other, the model is forced to learn misalignment rather than translation. This also applies to edge cases such as `<gap>` attached to a word (e.g., `<gap>-A-šùr`), which should be preserved rather than blindly removed.

## Why This Matters for Training and RL-Based Methods

Many participants have observed that standard supervised fine-tuning produces reasonable loss curves, while reinforcement or preference-based methods fail to improve or show no reward signal. In nearly all cases examined so far, this traces back to output non-conformance caused by the issues above.

If the model is penalized for: orthographic mismatches, bracket artifacts, inconsistent gap handling, or malformed named entities, then reward functions cannot reliably distinguish "closer" from "farther" outputs. **Addressing normalization and alignment first makes rewards smoother and learning signals usable.**

## Closing Note

None of this is meant as criticism of existing approaches; these are difficult problems, and much of the complexity comes from the philological nature of the data itself. The hope in sharing this publicly is to reduce duplicated effort and make preprocessing choices more transparent across submissions.

I will continue to share supplemental resources (including the onomasticon) as they are finalized, and I'm happy to discuss normalization or alignment strategies further if helpful to others.

---

## Character Lists (from host's comment)

**Transliterations allowed characters:**
`a A i I u U m M š Š n N b B r R t T l L k K G g í Í D d Ù ù á Á . ú Ú p P e E h H q Q 1 ṣ Ṣ é É < > à À 4 z Z s S ì Ì 5 _ 2 0 ½ w W 3 { } ṭ Ṭ 6 ⅓ 8 ⅔ 7 è È ⅚ 9 ¼ ! + ⅙ ı … ş İ :`

**Translations allowed characters:**
`' ? e E a A i I t T n N s S o O r R l L h H u U m M d D F f š Š - p P w W b B g G y Y . K k , C c v ā 1 ) ( < > z Z _ Q q 2 ī ṭ Ṭ 0 : 3 ½ 5 ; x ē 4 ū 6 ṣ Ṣ ⅓ 8 ' ! 7 j J ⅔ " " 9 – ⅚ ¼ ⅙ " ' ı — [ ] ğ â + à ş`

**Key normalization notes (from host):**
- Exception: ḫ is NOT in transliterations (use h instead)
- No subscripted numbers in test data (e.g., A-šùr-DU10, not A-šùr-DU₁₀)
- Sign values with diacritics: á à é è í ì ú ù (NOT a2, a3, a₂, etc.)
- Sign values with 4, 5, 6, ...etc. use integer numbers
- Determinatives: use {túg} not (tug) and not {tug₂}

---

## Comments (14 + more)

### Bilzard · Posted 17 days ago · 11 upvotes

@deeppast Regarding normalization, could you clarify which of the following is true for the test set?
1. Both transliterations and translations are already normalized (i.e., tokens like `<gap>` and `<big_gap>` are already present in both columns).
2. Only the translations are normalized. Participants must implement their own logic to convert x or ... into `<gap>` or `<big_gap>` for the test transliterations.

If Case 2 is true, the final scores will be highly sensitive to specific preprocessing choices. This could turn the competition into a "preprocessing lottery" and encourage over-fitting to the Public LB rather than improving the actual MT model.

---

### Anil Ozturk · 707th · Posted 2 months ago · 8 upvotes

I want to be sure on these cases:
- `<big_gap> <gap>` → `<big_gap>`
- `<gap> <big_gap> <gap>` → `<big_gap>`
- `<big_gap> <big_gap>` → `<big_gap>`
- `<gap> <gap>` → `<big_gap>`
- `someword-<gap> <gap>-someword` → `someword-<gap> <gap>-someword` OR `someword-<big_gap>-someword`?
- `<big_gap> <gap>-A-šùr` → `<big_gap> <gap>-A-šùr`
- `xxxx-kam (train.csv line 43)` → `<big_gap>-kam` OR `<big_gap> <gap>-kam`?

I think that having to figure out the normalization logic prevents us from focusing on the actual goal of the competition. Can't you share the transliteration-translation preprocessors you're using?

---

### MPWARE · 23rd · Posted 2 months ago · 1 upvote

I'm wondering how to interpret the "?" , "!" , and ":" for translations in the dataset instructions...

We have a lot of ?!: in training set translations. But do we have the same in test set? Should we remove all !?: from translations? Some make sense to me:
- ":" for a rate (e.g., "at the rate 6:1 for my tin")
- "?" for a genuine question in the translation text

---

### Adam Anderson (Competition Host) · Posted 2 months ago · 5 upvotes

*(provides character lists as listed above)*

---

### Lee Drake · 1486th · Posted 2 months ago · 4 upvotes

This is my main worry about participating in this contest. I've been working on cuneiform LLMs for the past two years, and a good text pipeline has to standardize the presentation from multiple script types (on my end I'm also working with Elamite, Sumerian, and Hittite). Getting it to align with ASCII helps learnability tremendously if one wants to leverage pre-trained models like T5 or NLLB. But I don't know how we prepare the unknown text - can we write an input pipeline (and prompt structure) to take in the unknown data with a submission?

---

### Yicong XIAO · Posted 2 months ago · 2 upvotes

For the subscripts used in the determinatives, do they also need to be transformed to either diacritics or plain numbers? e.g. should it be {tug₂} or {tug2}?

---

### Adam Anderson (Competition Host) · Posted 2 months ago · 6 upvotes

The expected format for {tug₂} or {tug2} is actually **{túg}**

For background, in ASCII ATF (CDLI) they don't use diacritics for ú = u2, and ù = u3, and so on. Further, in Oracc these numbers become subscripts: ú = u₂, etc. That second comment was intended to indicate that for the readings with 2 or 3 this dataset used diacritics instead of numbers or subscripted numbers (i.e. á à é è í ì ú ù; NOT a2, a3, etc.; NOT a₂, etc.). However, sign values with 4, 5, 6, …, 10, 12, 13, etc. are found in the dataset (e.g., DU10).

---

### Adam Anderson (Competition Host) · Posted 2 months ago · 4 upvotes (clarification)

Close, but let me be clear:
1. With the exception of ḫ, the test data has diacritics (š ṣ ṭ ā á à ī í ì ū ú ù - and upper case versions). If you're obtaining data from CDLI or ORACC, you will need to convert their formatted transliterations to this diacritic style (conversions are listed in the overview) — note ā ī ū are in translations, not transliteration text.
2. There are no subscripted numbers in the test data, so expect A-šùr-DU10 for example.
3. Keep diacritics for transliterations, but normalize them for translations of named entities, for example: A-šùr-DU10 (transliteration) --> Aššur-ṭāb (translation)
