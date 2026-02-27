# Dataset Update - Mind the Gaps

**Source:** https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/674136

**Posted by:** Ryan Holbrook (Kaggle Staff) · 4 days ago · 👍 15

---

## Original Post

Hi everyone, I just posted an update to the dataset that regularizes `<gap>` conventions. The `train.csv`, `published.csv`, the (hidden) `test.csv`, and the test set labels have all been updated. The competition host will follow up soon with more details. I will also be initiating a rescore of all current submissions tomorrow. I will keep you updated as this progresses. All new submissions will be scored against the updated labels.

**UPDATE 02/20/2026:** We are working on another (hopefully final) update that should address some of the issues raised here. I hope to have it out soon, likely Monday. We will delay the rescore until then.

---

## Comments (21)

---

### 📌 Pinned Comment

**Adam Anderson** (Competition Host) · 3 days ago · 👍 7

Thank you all for your quick observations in the updates, especially of the training data. I made a second update which should resolve most of the issues. I'll provide a complete list here of updates for the training data:

- parentheses `( )` = removed
- quotations `" "` = removed
- scare quotes `' '` = removed
- `fem.` = removed
- `sing.` = removed
- `pl.` = removed
- grammatical term `plural` = removed
- `PN` = `<gap>`
- added space around `<gap>` in translations (not transliterations)
- added some of the missing words before hyphens (i.e. `-gold` → `pašallu-gold` & `-tax` → `šaddutu-tax` & `-textile` → `kutānu-textile`)
- removed some stray `?`, but not able to do so completely
- returned fractions to decimals, for alignment purposes
- added missing transliterations, and some of the missing translations (but not all)

---

### Other Comments

---

**steubk** · 2 days ago · 👍 3 *(21st in this Competition)*

@deeppast Thanks for clarifying the updates to the train set translations. I have a few questions:
- Were the same updates applied to the test set?
- How are fractions represented in the test set—decimals (e.g., `0.5`) or Unicode characters (e.g., `½`)?
- What does `PN = <gap>` mean? Was the literal string "PN" replaced with `<gap>`, or were all personal names replaced with `<gap>`?

---

**Vishal Kishore** · 2 days ago · 👍 1 *(18th in this Competition)*

Just checking, is the data section updated? I can still see `fem.` `sing.` `pl.` in translations.

Edit - I noticed the apostrophe was removed, but I think it's important for translation quality. ref - The current train.csv has "Šāt-Annas representative", but the previous version had "Šāt-Anna's representative".

---

**MPWARE** · a day ago · 👍 5 *(23rd in this Competition)*

While waiting the update of update, I've reviewed the update and I'm getting lost now:

- What is the final policy for fraction? I see some fractions in translation and also just float numbers (rounded or not rounded): `2 minas 13.5`, `1.8333300000000001`.
- @deeppast You was saying in another post that we should convert all floating number to fraction, right? Why it's not normalized now?
- Some transliteration in english: `9a208f3b-1cbb-43a6-b870-566abe5ea9a1`
- `ד` still here (`009fb838-8038-42bc-ad34-5f795b3840ee`)
- Many `x` that should be `<gap>`: `04dd324f-...` (Um-x took), `1b89399d-...` (shekels for x shekels; 15 grain), `476e6eef-...` (When Ana-xs son and Ili-pi-usurs)
- Random possessive usage: `054fdba4-...` (to our own Amur-Ištar's sons)
- What should we do with `/`: `1252b18d-...` (qí-bi-ma um-ma SIG5-pí-/i-a-/šur-ma). Why it's not normalized now?
- Brackets: `19052127-...`, their right on a share `< by giving them >` a house-plot. Is that normal we still have them in the cleaned translation?
- A lot of not allowed chars in translation (`fem.` `pl.` `sing.`): `a44f089e-...`, `7e525e12-...`, `b64a5273-...`, `26ebe582-...`
- Orphan curly bracket: `8c1f39b5-...` (as follows: Of the 57 shekels of silver`}` that are available)
- Roman numbers: `c84fb0b6-...` (dated to the IVth month of the eponymy). Do we have to convert them to just number?

---

**Yurnero** · a day ago · 👍 1 *(11th in this Competition)*

@mpware by fractions he meant `1 / 3` or `1 / 6`. stuff like this. So these fractions are substituted with floats now. I have already lost a sub thinking about unicode fractions. Policy for fractions is unchanged.

---

**MPWARE** · a day ago · 👍 2 *(23rd in this Competition)*

Hi @samson8, so we should not try to convert `0.3333` to `⅓` and but only for `1 / 3`?

Look at the 2 examples below, sometimes we've to convert, sometimes not. It makes no sense to me. The instructions and the examples are not going in the same direction.

**Example 1** (`0b84671a-...`)

Transliteration excerpt:
```
2 né-pí-šu 15 ma-na.TA ú iš-tí-in né-pí-šu-um 10 ma-na ni-is-ha-sú DIRI ša-du-a-sú ša-bu-ú
ŠU.NÍGIN 42.3333 ma-na KÙ.BABBAR ṣa-ru-pá-am ku-nu-ki-a a-na a-lu-wa ù e-ni-ša-ri-im áp-qí-id-ma
```

Translation excerpt:
> "2 packages of 15 minas each plus a single package of 10 minas, its import duty added, its transport tariff paid - in all 42 ⅓ minas of refined silver under my seal, I entrusted to Aluwa and Enišārum..."

**Example 2** (`0faa50f7-...`)

Transliteration excerpt:
```
4 GÍN a-na ší-iṭ-ri-im ša pu-ki-im 1.3333 GÍN a-na e-re-qí-im qá-nu-e áš-qúl 1.6666 GÍN a sú-ba-ri-im áš-qúl
0.3333 ma-na KÙ.BABBAR a-na a-bar-ni-im áš-qúl 0.16666 GÍN a-na um-ṣí-im
```

Translation excerpt:
> "I paid 4 shekels for a scarf of -weave, 1.3333 shekel for a wagonload of reed; I paid 1.6666 shekel for; I paid 0.3333 mina of silver for an Abarnian textile, ⅙ shekel for a piece of dried meat, ¼ shekel for onions..."

Some are kept as floating numbers, some are fractions: `0.3333` → `0.3333`, `0.16666` → `⅙`, `0.5` → `0.5`

---

**Tarek Ziad** · 2 days ago · 👍 6

Honestly, am really frustrated. I've been working on many patterns (like `[…-Suffix]` and several others). Now with every dataset update, these patterns are gone or changed. My work on them is basically useless — it feels like all my time was wasted.

This cannot keep happening. If the dataset isn't stable, the competition should start only when it's ready. Also, are you planning to update the data one day before the competition ends? We need a stable dataset so our work actually counts.

---

**Jack** · 2 days ago · 👍 1 *(6th in this Competition)*

Having more complaints than submissions is craaaaaaaaazy

---

**MPWARE** · 3 days ago · 👍 14 *(23rd in this Competition)*

First, thank you for providing the updated, cleaner dataset - it's clear that a lot of effort went into improving data quality, and it will ultimately benefit the challenge.

I do have a couple of concerns I'd like to share:

**Mid-competition changes:** Updating the data and rules partway through the competition can be challenging for participants who have been working since the start. Many of us invested significant time normalizing and adapting to the original data, and these efforts may no longer be applicable. While I understand the intent to improve the dataset, this kind of change can feel discouraging from a fairness standpoint.

**Information consistency across platforms:** Some important clarifications appear to be shared on Discord but not reflected in the official Kaggle discussion or data description. For participants who rely solely on the Kaggle platform, this creates an uneven playing field. It would be very helpful if all critical information were consolidated in the official documentation.

That said, I'm still enjoying the challenge and plan to continue participating. To help avoid further rework, could you please provide:
- A detailed list of the normalization changes that were applied
- The updated list of characters allowed in transliteration and translation

Finally: "Dataset instructions" had not been updated and still ask us to use `big_gap`. `fem.` `plur.` are still here but you recommended to remove them.

---

**Yurnero** · 2 days ago · 👍 3 *(11th in this Competition)*

The thing is. This is obviously a good change that eliminates 2-token preprocessing gamble and should have been done in the first week. I'm sure Adam is a professional and knows his domain perfectly. Just sometimes people are unfamiliar with how many GPU/human hours could be burnt by solving a problem within a particular setting and that changing this setting could be a bit painful. Nevertheless, I'm sure that 'transitivity' of a translation quality still holds (in general) for the new test. Let's just hope that it is the last change~~

---

**Jack** · 2 days ago · 👍 3 *(6th in this Competition)*

Yes, it's a good change, but wowee I spent a lot of time on stuff that is now useless 🫠

---

**FabienDaniel** · 2 days ago · 👍 1 *(384th in this Competition)*

Concerning the removal of the quotes in translations, (many, all?) possessive English structures as `brother's`, `father's`, `Šalim-Aššur's` … became `brothers`, `fathers`, `Šalim-Aššurs` … Was it intended and will we have the same in the hidden test set?

---

**esprit** · 3 days ago · 👍 3 *(32nd in this Competition)*

It looks like there are still some `-x` left. Also, although the translation of `c97bb594-a5a1-4674-9496-48496e91c2ee` was originally correct, it has now been completely incorrect.

---

**Adam Anderson** (Competition Host) · 3 days ago · 👍 3

Thanks for pointing this out. I'll fix it and share a new update shortly.

---

**Oleg Yaroshevskiy** · 3 days ago · 👍 4 *(22nd in this Competition)*

I've spent just a few minutes on this:

1. Why is `you fem. plur. have written me, saying` — this one is confusing, same `that I acquired for myself(?)` → `that I acquired for myself?` etc.
2. `(ki)` → `{ki}`
3. `is in Iddin-Aššur's possession` → `is in Iddin-Aššurs possession`
4. subscripts
5. ḫ
6. some texts were extended (?)
7. quotations dropped
8. many digits normalized (?)

---

**Oleg Yaroshevskiy** · 3 days ago · 👍 3 *(22nd in this Competition)*

`9a208f3b-1cbb-43a6-b870-566abe5ea9a1` — both English:

> "`<gap>` talents of wool, `<gap>` 5 hides, `<gap>` 22 sacks, 4 black donkeys, 3 saddle-rugs for each, plus their harness - all this I gave to Ewarimuša."

> "From Ikūn-pīya to Ali-ahum: Earlier I gave a slave-girl to Buziya son of Asaya and he brought her to you. He did not give you the slave-girl, but returned and here I wrote his tablet about the price of the slave-girl, 0.5 mina 5 shekels of silver. My dear brother, there `<gap>`"

---

**Adam Anderson** (Competition Host) · 3 days ago · 👍 0

Thanks Oleg, yes your observations are correct. Thanks for catching that, I will make the update for the training data this week and post another update shortly.

---

**SHREYAS** · 3 days ago · 👍 2 *(16th in this Competition)*

@ryanholbrook certain questions regarding new data:
- Are `<big_gap>` eliminated?
- Should we merge multiple `<gap>` into one `<big_gap>` just in case they appear?
- Are `…` (ellipses) also removed?

---

**Adam Anderson** (Competition Host) · 3 days ago · 👍 1

Yes, that's right. `<big_gap>` has been replaced with `<gap>` and then deduplicated, so you should merge multiples. All ellipses should be removed as well and replaced with `<gap>`. I updated the guidance for that here: https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665209

---

**steubk** · 2 days ago · 👍 4 *(21st in this Competition)*

@deeppast Perhaps the new guidance would be clearer if presented in a new post rather than updating a month-old thread whose replies are no longer valid.

---

**Wisdom Aduah** · 3 days ago · 👍 1 *(1004th in this Competition)*

Does this mean `<big_gap>` will no longer be part of the hidden test.csv? I can see that they are not in the updated train.csv.

---

**Adam Anderson** (Competition Host) · 3 days ago · 👍 3

Yes, exactly, the test set was updated as well, no longer `<big_gap>`. You can see an updated post about that here: https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665209

---

**Jack** · 2 days ago · 👍 0 *(6th in this Competition)*

@ryanholbrook any update on rescoring? Also, will this wipe the leaderboard as well?

---

**Ryan Holbrook** (Kaggle Staff) · 2 days ago · 👍 4

There's another update incoming to address a couple other things pointed out here. I'll start the rescore once it's up. All of the submissions will be rescored, and the new scores will be reflected on the leaderboard. The new scores are posted as they are available, so while the rescore is ongoing the leaderboard will be a mix of old and new — I don't think it should take more than an hour or two to complete, though.

---

**AK** · 2 days ago · 👍 0 *(445th in this Competition)*

@ryanholbrook: is there a possibility for extension or a possibility of increasing the submissions per day, given the data is updated after 2 months of running?

---

*[This comment has been deleted.]*
