# How To Handle These Examples

**Source:** [Kaggle Discussion #664795](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/664795)

**Author:** [Jack](https://www.kaggle.com/jackvd) (6th in this Competition) · Posted 2 months ago · 22 upvotes

---

After working on cleaning the text for modelling, I've found some transliteration/translation pairs that seem weird and was hoping to get some clarification on if this stuff will be seen in the hidden test set or if it has been cleaned in a certain way that we should replicate. I'm bolding the text I'm questioning in the following examples. These examples were not cleaned.

## Example 1 — Determinatives in parentheses

**Transliteration:**
```
KIŠIB šu-(d)EN.LÍL DUMU šu-ku-bi-im KIŠIB ṣí-lu-lu DUMU ú-ku i-nu-mì i-dí-a-bu-um a-wa-sú iq-bi-ú 10 ma-na KÙ.BABBAR a-na ša-lim-a-šùr i-dí-in um-ma šu-ut-ma i-ṣí-ba-at KÙ-pì-a li-il₅-qé
```

**Translation:**
> Seal of Šu-Illil son of Šu-Kūbum, seal of Ṣilūlu son of Uku. When Iddin-abum spoke his will, he gave 10 minas of**ד**silver to Šalim-Aššur. He said: He may take it from the interest on my silver.""

## Example 2 — Scribal insertions in parentheses

**Transliteration:**
```
um-ma šu-ku-tum-ma a-na IŠTAR-lá-ma-sí ù ni-ta-aḫ-šu-šar qí-bi₄-ma mì-šu ša ta-áš-pu-ra-ni-ni um-ma a-tí-na-ma É-tum a-na lá be-tim i-tù-ar a-pu-tum a-na en-um-a-šùr i-xx-ni-ma e ší-na ga x ša lá ta-ḫa-dì-ri a-na IŠTAR-lá-ma-sí qí-bi₄-ma šu-ma a-ḫa-tí a-ta li-ba-am dì-ni-ší-im lá ta-ḫa-da-ar a-na ni-ta-aḫ-šu-šar qí-bi₄-ma TÚG-pì-ri-kà-ni ša e-zi-bu na-pí-ší-šu-nu ù ṭup-pu-ú lu ša-ṣú-ru pì-ri-kà-nu ša ma-tí ù tí-bu-lá ma-a-x iš-ta-ú-mu-ni a-dí en-um-a-šùr i-lá-kà-ni a ma-ma-an lá tù-šé-ri x GÍN KÙ.BABBAR (d)UTU-tap-pá-i ub-lá-ki-im 1 GÍN KÙ.GI ù x GÍN KÙ.BABBAR i-ku-pì-a ub-lá-ki-im
```

**Translation:**
> From Šukkutum to Ištar-lamassī and Nitahšušar: Why is that you **(fem. plur.)** have written me, saying: The house is no longer a house." Urgent, to Ennam-Aššur … Do not fear!. To Ištar-lamassī: If you are truly my sister, then encourage her. Do not fear. To Nitahšušar: Air the -textiles that I left. Also, the tablets should be guarded. The which Mati? and Tibula … have bought do not release (them) to anyone before Ennam-Aššur arrives. Šamaš-tappā'ī brought you x shekels of silver. Ikūn-pīya brought you 1 shekel of gold and x shekels of silver. "

## Example 3 — Bracketed insertions like "its excise [added]"

**Transliteration:**
```
30 ma-na KÙ.BABBAR ni-is-ḫa-sú DIRI ša-du-a-sú ša-bu ku-nu-ki-a a-na um-mì-a-ni-a ša ki-ma i-a-tí ù ḫi-na-a šu-ku-bu-um ú-bi₄-il₅ IGI a-mur-(d)UTU DUMU mì-šar-ra-bí IGI a-mur-(d)UTU DUMU ḫa-ri-im-tim 2 ma-na KÙ.BABBAR i-a-am 1 ma-na KÙ.BABBAR ša ḫi-na-a a pá-ni ILLAT-tim 1.5 ma-na KÙ.BABBAR ša um-mì-iš-ḫa-ra 15 GÍN KÙ.KI ša lá-ma-sí-tim ú a-šur-iš-tí-kál ŠÀ.BA 0.5 ma-na 5 GÍN ša lá-ma-sí-tim 0.33333 ma-na 5 GÍN KÙ.BABBAR ša ik-ri-bi-a mì-ma a-nim ni-is-ḫa-sú DIRI ša-du-a-sú ša-bu ku-nu-ki-a a ša ki-ma i-a-tí šu-ku-bu-um ú-bi₄-il₅ IGI lá-qé-ep DUMU i-zi-za-am-ì-lí IGI a-šur-na-da
```

**Translation:**
> 30 minas of silver, its excise [added], his transport fee paid, under my seals, Šu-Kūbum brought to my investors and my representatives and to hinnāya...

## Example 4 & 6 — Fractions (decimals vs. Unicode)

**Transliteration:**
```
2 né-pí-šu 15 ma-na.TA ú iš-tí-in né-pí-šu-um 10 ma-na ni-is-ḫa-sú DIRI ša-du-a-sú ša-bu-ú ŠU.NÍGIN 42.33333 ma-na KÙ.BABBAR ...
```

**Translation:**
> 2 packages of 15 minas each plus a single package of 10 minas...in all 42 ⅓ minas of refined silver...

## Example 5 — Very broken / messy text

**Transliteration:**
```
4 GÍN a-na ší-iṭ-ri-im ša pu-ki-im 1.3333300000000001 GÍN a-na e-re-qí-im qá-nu-e áš-qúl ...
```

**Translation:**
> I paid 4 shekels for a scarf of -weave, 1.3333 shekel for a wagonload of reed...

## Example 7 — Mostly broken for translation

**Transliteration:**
```
[...] x šu-a-x-… um-ma … … … … en-nam-a-šur … bi-ma …
```

**Translation:**
> [Obverse too broken for translation]

## Example 8 — Likely should have been removed

**Transliteration:**
```
lu-lu en-nam-a-šur ù a-bu-um-ša-lim ša ki-ma a-šùr-DU₁₀ DUMU e-lá-ma a-na a-šur-DU₁₀ DUMU a-lá-ḫi-im iṣ-bu-tù-ni-a-tí-ma ...
```

**Translation:** Lulu...

There's a lot more, like transliterations with lots of gaps but no '…' in the translation or the opposite scenario. I may share a notebook that contains more examples if there's any interest. Any help would be appreciated.

---

## Comments (5)

### Adam Anderson (Competition Host) · Posted 2 months ago · 5 upvotes

Thank you for your comment Jack! These errors and oversights in the data stem from the nature of the databases we used to gather enough texts for this challenge. Many of these databases are worked on by students with little oversight.

Regarding the specifics you mention:

- **Example 1.** The parentheses used as determinatives (e.g. (d)UTU) should be replaced with curly brackets (e.g. {d}UTU). This came from a different dataset which we attempted to harmonize with the rest, but this was one difference which we missed.
- **Example 2.** The first example includes scribal insertions in parentheses (fem. plur.). We have made sure to remove these from the hidden evaluation translations. So it would be best to remove the modern scribal insertions when you encounter them.
- **Example 3.** For instances of bracketed insertions like, "its excise [added]", it is sufficient to simply remove the brackets, since the specific phraseology is what we're hoping to train in a MT model, rather than a strict adherence to which words in the text is broken for this challenge.
- **Example 4 & 6.** The fractions are retained in the hidden test dataset. There you will find 2 ½ minas = 2 ½ ma-na, and NOT 2.5 ma-na. I realize this is a problem and I'm working on providing a supplemental dataset. Also, sometimes translators convert fractions to whole numbers in shekels instead of a literal translation.
- **Example 5.** This is a very broken (and messy text). The aspect highlighted has an additional closed square bracket. This can be remedied by using the substitutions described in the data, i.e. … = `<big_gap>`, and remove the square brackets (retaining the English translations).
- **Example 7 & 8.** Texts like this should probably have been removed, an oversight on my part.

I look forward to working together to get the best "gold standard" ML dataset for these texts!

---

### Jack (Topic Author) · 6th · Posted 2 months ago · 0 votes

Thanks! This is very helpful.

---

### Jack (Topic Author) · 6th · Posted 2 months ago · 0 votes

Apologies, but here are some more little snippets that I'd like to confirm should be removed without concern: "ofדsilver","myself()","< lil >", "< of firewood >"

---

### Adam Anderson (Competition Host) · Posted 2 months ago · 1 upvote

yes, I have no idea how a Hebrew dalet ד got in there!
- "ofדsilver" --> of silver
- "myself()" --> myself
- "< lil >" --> -lil (it is the end of a name like En-lil. Modern scribes / editors use these pointy brackets to insert signs which they think are missing in the text, i.e. ancient scribal omission.)
- "< of firewood >" --> of firewood

---

### MPWARE · 23rd · Posted 2 months ago · 1 upvote

@deeppast How will you handle 1 / 12, 7 / 12, 11 / 12? For example: Aššur-ṣulūlī took 5 11 / 12 shekels of silver. for wheat, we added; 7/12 shekel for 2 jars of beer we paid; 1 shekel silver we paid for a sheep

---

### Adam Anderson (Competition Host) · Posted 2 months ago · 5 upvotes

Let me put it this way, there are no instances of '/' in either the transliterations or translations of the public or private evaluation data.

---

### Navneet · Posted 2 months ago · 0 votes

What are those? @jackvd
