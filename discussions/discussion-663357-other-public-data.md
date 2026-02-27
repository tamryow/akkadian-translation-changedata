# Other Public Data

**Source:** [Kaggle Discussion #663357](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/663357)

**Author:** [manwithacat](https://www.kaggle.com/manwithacat) (216th in this Competition) · Posted 2 months ago · 27 upvotes

---

This might be useful: https://www.kaggle.com/datasets/manwithacat/oracc-akkadian-english-parallel-corpus

I'm sharing ORACC Akkadian–English Parallel Corpus with the community as a clean, ready-to-use set of aligned Akkadian transliteration → English pairs extracted from ORACC.

The material here is drawn from major ORACC projects focused on royal inscriptions and state/administrative archives (RIAo, RINAP, RIBo, SAAo), so it is not a purpose-built corpus of Old Assyrian / Old Akkadian merchant records. In other words: this dataset is best treated as a broad, high-quality Akkadian–English parallel resource—particularly relevant to Neo-Assyrian / Neo-Babylonian-style language and genres—useful for pretraining, baseline NMT, alignment experiments, and tooling, rather than a direct proxy for the Kaneš trade letters.

## ORACC Akkadian–English Parallel Corpus

This dataset contains parallel pairs of Akkadian transliteration (source) and English translation (target), extracted and aligned from the Open Richly Annotated Cuneiform Corpus (ORACC).

**Source Projects:**

- **RIAo** (Royal Inscriptions of Assyria online): Assyrian royal inscriptions ~2500–609 BCE
- **RINAP** (Royal Inscriptions of the Neo-Assyrian Period): Neo-Assyrian royal texts 744–609 BCE
- **RIBo** (Royal Inscriptions of Babylonia online): Babylonian royal inscriptions ~2500–539 BCE
- **SAAo** (State Archives of Assyria online): Letters and administrative texts 911–612 BCE

---

## Comments (2 + 4 more)

### Adam Anderson (Competition Host) · Posted 2 months ago · 7 upvotes

How very resourceful you are. As a matter of fact, I am quite familiar with this dataset, and I would urge caution in using it, mainly because these texts from Oracc are very different from the Old Assyrian archives, in terms of time period and genre.

First, there are no other Old Assyrian texts in the Oracc data, and only very few texts of a contemporary time period. The vast majority of these texts are from the first millennium, and therefore are about 1000 years later in time, which makes a huge impact on the use of the language.

Second, we found in using this dataset that there were a large number of lexical lists, which were used in antiquity to record Akkadian to Sumerian equivalencies. Many of these lexical lists are also quite late (i.e. Late Babylonian), and therefore they will contain words which have no bearing on the Old Assyrian texts or the ways in which they wrote / spoke.

I understand that it is desirable to find as much data as possible for this challenge, but consider this. If you were building a Machine Translation model for modern English, would you also include Middle English texts, or maybe Old English lexicons? Probably not, but that's just my point of view.

---

### manwithacat (Topic Author) · 216th · Posted 2 months ago · 1 upvote

I felt it was the least worst option available to try and add something to my model that was vaguely Akkadian. I suppose using your analogy if I was trying to build a machine translation model for modern English and all I had was middle English then maybe I could at least extract some nouns or names or guess at some grammar rules from it. Sumer Is Icumen In…

---

### Adam Anderson (Competition Host) · Posted 2 months ago · 2 upvotes

I understand, in fact I tried this myself. I found that the genre is lost / muddled in translation by including all of this royal inscription text. Some words are generic enough that they are used in many different contexts, so when there's a bunch of examples from the first millennium of words with contexts like kings, conquests, priests, sacrifices, and the like, it creates a very different vector for words which in Old Assyrian are used with economic contexts (almost exclusively).

To put it in another way, the sentence in Old Assyrian: "he should send the money to me, and I will pay the tax", under the influence of Neo-Assyrian or Neo-Babylonian royal inscriptions might come out as "he shall send me the tithes, and I will make an offering". This is a made up example, but it is very apparent in the AICC translations from 2023 of the CDLI (https://aicuneiform.com/).

> *(4 more replies)*
