# Deep Past Challenge - Translate Akkadian to English

**URL:** https://www.kaggle.com/competitions/deep-past-initiative-machine-translation

> Bringing Bronze Age Voices Back to Life – Machine Translation of Old Assyrian Cuneiform

**Competition Type:** Featured Code Competition | **Status:** ~1 month to go

---

## Overview

The Deep Past Challenge asks a bold question: Can AI decode 4,000-year-old business records? In this competition, you will help decode the everyday business records of ancient Assyrian merchants. Using data from 8,000 cuneiform texts, your goal is to build a translation system for Old Assyrian. Thousands more like them lie unread in museum drawers around the world. Your work can help bring their voices back into the story of humanity.

- **Start:** 2 months ago
- **Close:** ~1 month to go

---

## Description

Four thousand years ago, Assyrian merchants left behind one of the world's richest archives of everyday and commercial life. Tens of thousands of clay tablets record debts settled, caravans dispatched, and discuss day-to-day family matters. Today, half of these tablets remain silent, not because they're damaged, but because so few people can read the language pressed into their clay. Many have sat untranslated in museum drawers for more than a century.

The Deep Past Challenge turns this ancient mystery into a modern machine-learning problem by inviting competitors to help unlock the largest untranslated archive of the ancient world. We invite you to build translation models for Old Assyrian cuneiform tablets: Bronze Age texts that have sat unread in museum collections for over a century.

Old Assyrian—the dialect used on these tablets—is an early form of Akkadian, the oldest documented Semitic language. Nearly twenty-three thousand tablets survive documenting the Old Assyrian trading networks that connected Mesopotamia to Anatolia. Only half have been translated, and less than a dozen scholars in the world are specialized to read the rest.

These aren't the polished classics of Greece and Rome, curated and copied by scribes who chose whose voices survived. These are unfiltered, straight from the people who wrote them: letters, invoices and contracts written on clay by ancient merchants and their families. They're the Instagram stories of the Bronze Age: mundane, immediate, and breathtakingly real.

Your task is to build neural machine-translation models that convert transliterated Akkadian into English. The challenge: Akkadian is a low-resource, morphologically complex language where a single word can encode what takes multiple words in English. Standard architectures built for modern, data-rich languages fail here. Crack this problem and you'll give voice to 10,000+ untranslated tablets. And you'll do more than revive the past: you'll help pioneer a blueprint for translating the thousands of endangered and overlooked languages—ancient and modern—that the AI age has yet to reach.

---

## Evaluation

Submissions are evaluated by the **Geometric Mean of the BLEU and the chrF++ scores**, with each score's sufficient statistics being aggregated across the entire corpus (micro-average). You may refer to the [SacreBLEU library](https://github.com/mjpost/sacrebleu) for implementation details.

### Submission File

For each `id` in the test set, you must predict an English translation of the associated Akkadian transliteration. Each translation should comprise a single sentence. The file should contain a header and have the following format:

```
id,translation
0,Thus Kanesh, say to the -payers, our messenger, every single colony, and the...
1,In the letter of the City (it is written): From this day on, whoever buys meteoric...
2,As soon as you have heard our letter, who(ever) over there has either sold it to...
3,Send a copy of (this) letter of ours to every single colony and to all the trading...
```

---

## Timeline

| Date | Event |
|------|-------|
| December 16, 2025 | Start Date |
| March 16, 2026 | Entry Deadline |
| March 16, 2026 | Team Merger Deadline |
| March 23, 2026 | Final Submission Deadline |

All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted.

---

## Prizes

| Place | Prize |
|-------|-------|
| 1st Place | $15,000 |
| 2nd Place | $10,000 |
| 3rd Place | $8,000 |
| 4th Place | $7,000 |
| 5th Place | $5,000 |
| 6th Place | $5,000 |

**Total Prize Pool: $50,000**

---

## Code Requirements

Submissions to this competition must be made through Notebooks. In order for the "Submit" button to be active after a commit, the following conditions must be met:

- CPU Notebook <= 9 hours run-time
- GPU Notebook <= 9 hours run-time
- Internet access disabled
- Freely & publicly available external data is allowed, including pre-trained models
- Submission file must be named `submission.csv`

---

## Dataset Instructions

By far the biggest challenge in working with Akkadian / Old Assyrian texts is dealing with the formatting issues. As they say, "garbage in, garbage out" and unfortunately, the format of text in transliteration poses challenges at each step of the ML workflow, from tokenization to the transformation and embedding process.

### Texts in Transliteration

Main formatting challenges: in addition to the standard transliteration format, with hyphenated syllables, additional scribal additions have encumbered the text with superscripts, subscripts, and punctuations only meaningful to specialists in Assyriology.

- **Capitalization:** When the first letter of a word is capitalized it implies the word is a personal name or place name (proper noun). When the word is in ALL CAPS, it is a Sumerian logogram.
- **Determinatives:** Used as a classifier for nouns and proper nouns, printed in superscript format with curly brackets (e.g. `a-lim{ki}`, `A-mur-{d}UTU`).
- **Broken text:** Standardized with two markers: `<gap>` for a single broken sign, and `<big_gap>` for more than one sign.

### Texts in Translation

There is currently no complete or extensive database for translations of ancient cuneiform documents, and this is especially true for the Old Assyrian texts. The dataset was gathered from books and articles, digitized with OCR and LLM corrections. A lexicon of proper nouns is included in the dataset.

### Modern Scribal Notations

Additional scribal notations include:

| Symbol | Meaning |
|--------|---------|
| `!` | Scholar is certain about a difficult reading |
| `?` | Scholar is uncertain about a difficult reading |
| `/` | Signs belonging to a line found below the line |
| `:` | Old Assyrian word divider sign |
| `( )` | Comments for breaks and erasures |
| `< >` | Scribal insertions/corrections |
| `<< >>` | Demarcation of errant or erroneous signs |
| `˹ ˺` | Half brackets for partially broken signs |
| `[ ]` | Square brackets for clearly broken signs |
| `{ }` | Curly brackets for determinatives |

### Formatting Suggestions

**Remove (modern scribal notations):**
- `!` (certain reading)
- `?` (questionable reading)
- `/` (line divider)
- `: OR .` (word divider)
- `< >` (scribal insertions, but keep the text in translit/translations)
- `˹ ˺` (partially broken signs)
- `[ ]` (remove from document level transliteration, e.g. `[KÙ.BABBAR]` → `KÙ.BABBAR`)

**Replace (breaks, gaps, superscripts, subscripts):**

| Original | Replace with |
|----------|-------------|
| `[x]` | `<gap>` |
| `… ` | `<big_gap>` |
| `[… …]` | `<big_gap>` |
| `{ki}` | `ki` |
| `il5` | `il5` (same for any subscripted number) |

### Additional Characters & Formats

| Character | CDLI | ORACC | Unicode |
|-----------|------|-------|---------|
| á | a2 | a₂ | |
| à | a3 | a₃ | |
| é | e2 | e₂ | |
| è | e3 | e₃ | |
| í | i2 | i₂ | |
| ì | i3 | i₃ | |
| ú | u2 | u₂ | |
| ù | u3 | u₃ | |
| š | sz | š | U+161 |
| Š | SZ | Š | U+160 |
| Ṣ | s, | ṣ | U+1E63 |
| ṣ | S, | Ṣ | U+1E62 |
| ṭ | t, | ṭ | U+1E6D |
| Ṭ | T, | Ṭ | U+1E6C |
| ' | ' | ʾ | U+02BE |
| 0-9 | 0-9 | subscript ₀-₉ | U+2080-U+2089 |
| xₓ | Xx | subscript ₓ | U+208A |
| ḫ | h | h | U+1E2B |
| Ḫ | H | H | U+1E2A |

> **Note:** Training data has Ḫ ḫ but the test data has only H h. Simple substitution: Ḫ ḫ → H h

### Akkadian Determinatives in Curly Brackets

| Determinative | Meaning |
|---------------|---------|
| `{d}` | dingir 'god, deity' — preceding non-human divine actors |
| `{mul}` | 'stars' — preceding astronomical bodies and constellations |
| `{ki}` | 'earth' — following a geographical place name or location |
| `{lu₂}` | LÚ preceding people and professions |
| `{e₂}` | {É} preceding buildings and institutions |
| `{uru}` | (URU) preceding names of settlements |
| `{kur}` | (KUR) preceding lands, territories and mountains |
| `{mi}` | munus (f) preceding feminine personal names |
| `{m}` | (1 or m) preceding masculine personal names |
| `{geš}/{ĝeš}` | (GIŠ) preceding trees and things made of wood |
| `{tug₂}` | (TÚG) preceding textiles and other woven objects |
| `{dub}` | (DUB) preceding clay tablets and documents |
| `{id₂}` | (ÍD) preceding names of canals or rivers |
| `{mušen}` | (MUŠEN) preceding birds |
| `{na₄}` | (na4) preceding stone |
| `{kuš}` | (kuš) preceding (animal) skin, fleece, hides |
| `{u₂}` | (Ú) preceding plants |

---

## Citation

Abdulla, F., Agarwal, R., Anderson, A., Barjamovic, G., Lassen, A., Ryan Holbrook, and María Cruz. *Deep Past Challenge - Translate Akkadian to English.* https://kaggle.com/competitions/deep-past-initiative-machine-translation, 2025. Kaggle.

---

## Competition Stats

- **Prizes & Awards:** $50,000
- **Entrants:** 9,329
- **Participants:** 2,421
- **Teams:** 2,146
- **Submissions:** 31,136

**Tags:** Translation, History, Text, Custom Metric

---

*Competition Host: Deep Past Initiative*
