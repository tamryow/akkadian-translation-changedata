# Compiled Discussions To Read (Avoid Bad Advice)

**Source:** [Deep Past Challenge - Translate Akkadian to English | Kaggle](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/668402)

**Competition:** Deep Past Initiative · Featured Code Competition · a month to go

**Author:** [Jack](https://www.kaggle.com/jackvd) (6th in this Competition) · Posted a month ago · 78 upvotes

---

If you feel stuck or have any questions, here are all the discussions you should read over:

- [Two practical stumbling blocks in Akkadian → English MT (and how to address them)](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665209)
- [The translation column of the final test predictions into the corresponding <gap> and <big_gap> tags](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/664948)
- [How To Handle These Examples](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/664795)
- [Other Public Data](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/663357)
- [Incomplete translations](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/663849)
- [Unicode Fractions vs Decimals: LB Score Unchanged?](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665101)
- [How to handle dot h/H?](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665949)
- [Question about OA_Lexicon_eBL.csv - Personal Name Spelling Inconsistency with Ground Truth](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/664905)

You should also review the [dataset instructions](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/overview/dataset-instructions) section of the overview page.

---

## Comments (11)

### Angantyr · Posted a month ago · 1 upvote

[Discussion on the Old Assyrian calendar and how to handle month names](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/667480#3390747)

---

### Assia Benkedia · 48th in this Competition · Posted a month ago · 1 upvote

Hi [@jackvd](https://www.kaggle.com/jackvd), Thank you for compiling and sharing these discussions 🙏. I've read through them carefully and they were genuinely helpful, especially in clarifying which approaches tend to hurt performance rather than help. I wanted to ask a few quick clarification questions, if you don't mind. I've trained several models now and while training loss keeps improving, my leaderboard score seems to have plateaued, so I'm trying to understand where the real leverage is.

- **Training data:** Did you train using only `train.csv`, or we have to incorporate any external sources (e.g. ORACC / MTM24 / published_texts)?
- **Sentence alignment:** Did you perform sentence-level alignment on all ~1,581 documents, or only on the longer documents that exceed the 512 token limit?
- **ḫ / h handling:** In the training data, did you normalize ḫ -> h (and Ḫ -> H) before training, or keep the original forms and rely on the model?
- **Model strategy:** Did you focus on a single strong model, or did you find ensembling multiple models to be necessary? I can ensemble my best checkpoints, but I'm wondering whether a single well-trained model is already sufficient.

Thanks again for taking the time to share your insights. They've helped cut through a lot of confusing or misleading advice, and I really appreciate it.

---

### Adam Anderson (Competition Host) · Posted a month ago · 1 upvote

Thanks JACK! These are all excellent guides for those wishing to increase their %

If we consider that the document level data needs to be processed in terms of sentences in alignment, that will probably be what separates the top leaders from the rest.

---

### MPWARE · 23rd in this Competition · Posted a month ago · 0 votes

Hi [@deeppast](https://www.kaggle.com/deeppast), Do you have an answer for dot h/H? https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665949

Or maybe you cannot disclose such information on how you preprocess dot h/H?

Currently I'm dealing with it as augmentation, I keep dot h/H as is and the I replace randomly by regular h/H with an augmentation process. But I'm quite sure it could be better.

Thanks.

---

### Jack (Topic Author) · 6th in this Competition · Posted a month ago · 3 upvotes

Replace them with h/H.

> *(8 more replies hidden)*

---

### *(This comment has been deleted.)*

---

### Simo Medamro · Posted a month ago · -2 votes

HEY SIR tokenizer("a-na i-tù-ra-ma") Im running this and its taking too much time. what could be the problem?

---

### Rami Ismael · Posted 4 hours ago · 0 votes

Thank you for sharing and curating this information

---

### Angantyr · Posted 5 days ago · 0 votes

[@deeppast](https://www.kaggle.com/deeppast) [@ryanholbrook](https://www.kaggle.com/ryanholbrook) This thread is a good source of typical stumbling blocks with answers and insights on their mitigation. Could we get it pinned along with the "Typical stumbling blocks" thread? It could help spreading the base knowledge the Community has come up with.

---

### Navneet · Posted a month ago · 0 votes

Avoid Bad Advice? [@jackvd](https://www.kaggle.com/jackvd)

---

### Jack (Topic Author) · 6th in this Competition · Posted a month ago · 6 upvotes

I've seen some notebooks and discussions giving bad advice to new competitors or people struggling. I'm hoping this helps avoid that problem and get more people on the right path to improving

---

### *(This comment has been deleted.)*

---

### Leo Withrow · 401st in this Competition · Posted a month ago · 0 votes

Should we be using pre-trained models, or should we be fine-tuning models like byT5 ourselves?

---

### Angantyr · Posted a month ago · 0 votes

[@jackvd](https://www.kaggle.com/jackvd) Considering the [Incomplete translations](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/667483) topic [this discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/667483) gives more potential for data cleaning. It also sheds light on the problem of incomplete transliterations.
