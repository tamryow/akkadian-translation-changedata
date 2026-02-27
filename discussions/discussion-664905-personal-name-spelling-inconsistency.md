# Question about OA_Lexicon_eBL.csv — Personal Name Spelling Inconsistency with Ground Truth

**Source:** [Kaggle Discussion #664905](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/664905)

**Author:** [Reki](https://www.kaggle.com/reki) (20th in this Competition) · Posted 2 months ago · 4 upvotes

---

Hi everyone,

I've been trying to use the "OA_Lexicon_eBL.csv" lexicon for post-processing to verify personal names in translations. However, I noticed that the `norm` field in the lexicon often differs from the actual spelling used in the ground truth translations.

## Examples of Inconsistency

| Source (transliteration) | Lexicon norm | Ground Truth spelling |
|--------------------------|--------------|----------------------|
| šu-ku-bi-im | Šu-Kūbim | Šu-Kūbum |
| šu-ta-mu-zi | Šu-Tammazi | Šu-Tammuzī |
| e-lá-a | Elā(ya) | Elaya |
| a-bi₄-lá | Abela | Abila |

## Statistics

- Total personal names detected in training data: **11,381**
- Exact match with lexicon norm: **37.2%**
- Fuzzy match (85% similarity): **73.3%**
- Still unmatched after fuzzy matching: **26.7%** (~3,041 names)

## Questions

1. Is this spelling variation intentional? (e.g., different scholarly conventions)
2. Is there a recommended way to use the lexicon for name verification/correction?
3. Are there any additional resources that map between these spelling variants?

---

## Comments (3)

### Adam Anderson (Competition Host) · Posted 2 months ago · 1 upvote

Yes, Angantyr is correct, and your questions are worth addressing one by one:

**(1) Spelling variation** exists at both the transliteration and normalization (unfortunately). For example we find:
- Ahu-waqar = A-hu-wa-qar & A-hu-qar
- Ahuwaqar = A-hu-wa-qar & A-hu-qar

This discrepancy is because there are many scholars all over the world doing their best to normalize the names on these texts, but there are not yet firmly established conventions for every name encountered on the texts. I realize this is a big issue, since most of the OOV (out of vocabulary) words are going to be proper nouns / names. So I'm working on getting a list of spellings and normalizations together for the supplemental data.

**(2) Most of the names** are provided in the OA_Lexicon_eBL.csv and given a "PN" type (instead of "Word"). And I will share a more robust onomasticon (list of names) shortly.

**(3) All the resources** we provided are what is currently available in digital format. There are lists of personal names in book publications in the index of the major text editions, and specialist studies (e.g. https://archive.org/details/veenhof-1972-assyrian-trade/page/n515/mode/2up). But these are rarely accessible online as far as I'm aware.

---

### Reki (Topic Author) · 20th · Posted 2 months ago · 0 votes

OK. Thank you for your reply.

---

### Angantyr · Posted 2 months ago · 0 votes

Do you mean the differences between normalized words and the translations? From what I understand, normalization process gives you the reconstructed pronunciation in Old Assyrian, while the translation gives you the translated version, expected in the `translation` field. Several transliterations can result in the same normalization, though there shouldn't be normalizations resulting in different translations.
