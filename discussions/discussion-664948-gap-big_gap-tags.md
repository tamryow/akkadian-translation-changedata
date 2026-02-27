# The translation column of the final test predictions into the corresponding `<gap>` and `<big_gap>` tags

**Source:** [Kaggle Discussion #664948](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/664948)

**Author:** emoji_people耶✌ (16th in this Competition) · Posted 2 months ago · 49 upvotes

**Tags:** Denoising · Exploratory Data Analysis · Optimization

---

I trained the model by replacing all instances of … [x], x, etc. in the transliteration column of train.csv with `<gap>` and `<big_gap>`, then made predictions on test.csv. Meanwhile, I replaced all … in the prediction results with `<big_gap>` and all x with `<gap>`. My LB score reached 30.3, and I have released the training code, the converted datasets as well as the submission code.

I'll share my scoring progress and implementation details here in the next steps, and hope this helps you all.

## Training Progress (Stage 1)

| LB | Size | Submit time | Epoch | Training Loss | Validation Loss | ChrF | Notes |
|----|------|-------------|-------|---------------|-----------------|------|-------|
| 31.3 | 725B | - | 10 | 0.290900 | 0.418788 | 5.175934 | revised the `<gap>` `<big_gap>` |
| 31.0 | 569B | 19min | 10 | 0.304600 | 0.421686 | 5.082081 | revised the `<gap>` `<big_gap>`, determinatives, fraction such as ¼, curly braces {} and delete parentheses (). |
| 31.5 | 762B | 21min | 10 | 0.282200 | 0.389588 | 5.320788 | Shortened and aligned the 14 sentences with length exceeding 512, resulting in a total of 1595 pieces of data; meanwhile, revised the `<gap>` `<big_gap>`, determinatives, fraction such as ¼, curly braces {} ,and delete slash /, parentheses (). |
| 31.8 | 749B | - | 10 | 0.297200 | 0.400207 | 5.364566 | Shortened and aligned the 14 sentences with length exceeding 512, resulting in a total of 1595 pieces of data; meanwhile, revised the `<gap>` `<big_gap>` |
| 32.3 | 695B | 19min | 10 | 0.296600 | 0.385465 | 5.364575 | Shortened and aligned the 16 sentences with length exceeding 512, resulting in a total of 1604 pieces of data; meanwhile, revised the `<gap>` `<big_gap>`, determinatives, fraction such as ¼, curly braces {} ,keep ! ? (),and delete slash / ,fem. plur. sing. pl. |

## Training Progress (Stage 2 — "I'm back")

| LB | Size | Submit time | Epoch | Training Loss | Validation Loss | ChrF | Notes |
|----|------|-------------|-------|---------------|-----------------|------|-------|
| 32.8 | 797B | 17min | 10 | 0.277100 | 0.370077 | 6.596245 | MAX_LENGTH=385, revised `<gap>`/`<big_gap>`, Ensure `<gap>` on both sides exist simultaneously or absent simultaneously, All subscript numbers uppercase, keep determinatives(Ḫ,ḫ), delete ! ? () " ; — - – < > ⌈ [ ] + ʾ / ,fem. plur. sing. pl., total of 1703 pieces |
| 33.0 | 699B | 17min | 10 | 0.276200 | 0.353537 | 5.957525 | MAX_LENGTH=475, same as above, total of 1703 pieces |
| 33.3 | 820B | 18min | 10 | 0.284400 | 0.351412 | 5.638265 | MAX_LENGTH=512, same as above, total of 1703 pieces |

At present, I have basically aligned the 94 filtered documents with lengths exceeding 512 characters, and revised nearly 100 documents with abnormal length ratios. As for why MAX_LENGTH is set to 385, the reason is CUDA out of memory.

---

## Comments (21)

### Gaurav Rawat · 447th in this Competition · Posted 7 days ago · 1 upvote

I dunno got me batch size has been funny in lower recording better cv than big .. trying to figure out the reason why :( and smaller models working better so far

---

### emoji_people耶✌ (Topic Author) · 16th · Posted 7 days ago · 1 upvote

It actually doesn't have much to do with the batch size. The main issue is that the data has a lot of truncation and inconsistency, which leads to large score fluctuations. So standardizing the data well is the key to this competition. Good luck.

---

### Lily-S04 · 928th · Posted 7 days ago · 1 upvote

Thank you for sharing. This discussion is very helpful for me. I'm a beginner, so please excuse my question, but why does your training strategy table only show chrF? In my own training, the BLEU score is extremely low, like 0.00… Since the final evaluation metric is the geometric mean of BLEU and chrF, is this really okay?

---

### emoji_people耶✌ (Topic Author) · 16th · Posted 7 days ago · 0 votes

It doesn't really matter much. Although this can't directly reflect the leaderboard score, it still gives us a general idea of how the model is performing, and I think that's sufficient for now.

---

### Lily-S04 · 928th · Posted 7 days ago · 1 upvote

Thank you for your response. I have another question. Looking at public inference notebooks, I noticed that many people are using almost the same training models. Why is this the case? Also, is it considered a best practice to take these publicly available models and fine-tune them as a starting point (pre-trained model) on a new dataset that has been pre-processed with tags like `<gap>`?

---

### cswwp · 428th · Posted a month ago · -2 votes

想问下，连词符号应该去掉吗？例如A-mur-{d}UTU 转换成Amur D UTU 或 Amur DUTU ？ 看到你之前清洗后的数据还是包含连词符的，官方给的描述还是比较含糊的

---

### emoji_people耶✌ (Topic Author) · 16th · Posted a month ago · 0 votes

不能去掉，完全不可以，需要处理的主要是转换为gap和big_gap,以及浮点数字从0.3333到⅓这样，没有任何/,然后是罗马数字变为阿拉伯数值 X->10,还有就是限定词，transliteration列的()转为{},其他的标点符号就看你自己个人了，目前没有统一的方法，你可以融合几个不同训练数据的模型，来弥补这些差异，至少现在公开的code，就是这样，竟然达到了34.2。所以保留你的A-mur-{d}UTU，现在就是最完美的样子了

---

### Preechanon Chatthai · 676th · Posted 2 months ago · 1 upvote

i can ask u? what u use method for solve problems hallucination and repetition word???

---

### emoji_people耶✌ (Topic Author) · 16th · Posted 2 months ago · 0 votes

I haven't reached the stage of solving this problem yet. The maximum token capacity of my current code model is 512, and hallucinations tend to come with repeated words when the text length increases. I think this issue can be addressed through the following two approaches:
1. Increase the token capacity, which however requires greater computing power.
2. Truncate long sentences into smaller ones by semantic meaning for training, but it will take some time to do.

Good luck

---

### Jack · 6th · Posted 2 months ago · 1 upvote

How the heck are you aligning sentences to actually improve your score? I've spent hours going through the sentence alignment file to create sentences and manually verified everything and all it did was lower my score.

> *(10 more replies)*

---

### QianYuu · 518th · Posted 2 months ago · 1 upvote

"Shortened and aligned the 14 sentences with length exceeding 512, resulting in a total of 1595 pieces of data" How is this implemented?

---

### emoji_people耶✌ (Topic Author) · 16th · Posted 2 months ago · 2 upvotes

I implemented this manually. Although the organizer released the file Sentences_Oare_FirstWord_LinNum.csv, I noticed that the truncation logic does not seem to include numeric characters, which prevented me from truncating sentences accurately. (It is also possible that I misunderstood the usage instructions.) Therefore, I manually truncated the translation and transliteration columns with content length exceeding 512 to achieve sentence-level alignment. This process also helped me gain a better understanding of Akkadian. The current 0.5-point improvement has boosted my confidence significantly. My next task will likely be to further optimize sentence alignment. Given my lack of computing resources and reliance on Kaggle's GPU, a 512 token limit is currently the optimal choice. :)

---

### QianYuu · 518th · Posted 2 months ago · 1 upvote

Thank you. I'm also studying Sentences_Oare_FirstWord_LinNum.csv and have made some attempts, but the LB has dropped. I need to take another look.

---

### Jack · 6th · Posted 2 months ago · 1 upvote

Same here 😅 it'll be worth it to figure out though

---

### QianYuu · 518th · Posted a month ago · 0 votes

Your 33.0 LB is really great. I believe 33.0 is definitely not your limit. Currently, I haven't made any significant breakthroughs in sentence alignment. I'll study it some more.

---

### emoji_people耶✌ (Topic Author) · 16th · Posted a month ago · 0 votes

Aligning documents with a length of over 512 characters should only serve to expand vocabulary. For score improvement, it is still necessary to truncate the corresponding erroneous sentences in the transliteration and translation columns. These errors can be easily identified using the ratio metric. Thank you for your response. :)

---

### QianYuu · 518th · Posted a month ago · 2 upvotes

Yes, I found that many character lengths didn't match. I thought it was because my character segmentation wasn't good enough, haha, turns out that just deleting those characters solved the problem.

---

### Angantyr · Posted a month ago · 2 upvotes

Some transliterations or translations are truncated and don't match. I made a list of the transliteration OARE IDs along with a short analysis based on the texts covering train.csv and Sentences_Oare_FirstWord_LinNum.csv.

---

### emoji_people耶✌ (Topic Author) · 16th · Posted a month ago · 0 votes

Yes, direct deletion is the fastest method. However, attempting truncation allows us to retain a great deal of semantic information.

---

### Preechanon Chatthai · 676th · Posted 2 months ago · 0 votes

i think mayby domain in test very difference train set and format text diff. i trained model by sentence level. i sentence alignment 8000 sentence can more gm in val set so high (train 80% val 20%) but submit get score 30

---

### QianYuu · 518th · Posted 2 months ago · 0 votes

My situation is similar to yours; my score is 31.6.

---

### Preechanon Chatthai · 676th · Posted 2 months ago · 0 votes

i think preprocess and postprocess more important than model

> *(3 more replies)*

---

### einherjer · 847th · Posted 2 months ago · 0 votes

@qifeihhh666 what is the rationale of replacing all instances of … [x], x, etc. in the transliteration column only and not in the translation column as well?

---

### emoji_people耶✌ (Topic Author) · 16th · Posted 2 months ago · 0 votes

The translation column needs to be converted into `<gap>``<big_gap>`

---

### einherjer · 847th · Posted a month ago · 1 upvote

@qifeihhh666 Yes, I get that the translation needs to be converted to `<gap>` and `<big_gap>`. However, if I understood correctly, you are predicting translations with x, [x], .. (i.e. without `<gap>` and `<big_gap>`) and then as a post-processing step, you are converting the predictions with x, [x], … to `<gap>` and `<big_gap>` (am I right?). I wonder why one would do this as a post-processing step. Why not just clean the transliteration and translation before training in the first place? Is there some logic behind that?

---

### *(This comment has been deleted.)*

---

### emoji_people耶✌ (Topic Author) · 16th · Posted a month ago · 0 votes

That was the case at the very beginning, but it's totally different now, ever since the score of 31.3.

---

### Aaron Bornstein · 16th · Posted 2 months ago · 0 votes

It's strange i tried this and dropped to from 28.3 to 27.6 I wonder what I did wrong

---

### emoji_people耶✌ (Topic Author) · 16th · Posted 2 months ago · 0 votes

The translation column needs to be converted into `<gap>``<big_gap>`

---

### Aaron Bornstein · 16th · Posted 2 months ago · 1 upvote

Strange I did this though... (code snippet for gap replacement function provided)

---

### Angantyr · Posted 2 months ago · 4 upvotes

The oare_id from the train.csv matches the text_uuid from the Sentences_Oare_FirstWord_LinNum.csv.

---

### emoji_people耶✌ (Topic Author) · 16th · Posted 2 months ago · 2 upvotes

The oare_id from the train.csv matches the text_uuid from the Sentences_Oare_FirstWord_LinNum.csv.

---

### Sue the · 915th · Posted 2 months ago · 1 upvote

I got it! Thank you very much!
