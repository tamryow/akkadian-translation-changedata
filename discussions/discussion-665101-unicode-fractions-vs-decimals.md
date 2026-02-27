# Unicode Fractions vs Decimals: LB Score Unchanged?

**Source:** [Kaggle Discussion #665101](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/665101)

**Author:** [Hrithik Reddy](https://www.kaggle.com/hrithik22122) (1st in this Competition) · Posted 2 months ago · 9 upvotes

---

Following the host's comment regarding the hidden test dataset using Unicode fractions (e.g., ½, ⅓, 2 ½) instead of decimals/floats, I implemented a post-processing step to align my model's output with the expected format.

## The Context

In the discussion "How To Handle These Examples", the host mentioned:
> "The fractions are retained in the hidden test dataset... you will find 2 ½ minas... and NOT 2.5 ma-na."

## My Approach

I wrote a script to dynamically convert decimal patterns in my predictions to their closest Unicode fraction equivalents (using limit_denominator to catch 0.333... as ⅓).

Examples:
- 42.33333 ma-na → 42 ⅓ ma-na
- 1.25 GÍN → 1 ¼ GÍN

## The Issue

Despite this correction clearly matching the host's description of the ground truth format, my LB score remained exactly the same (to the 4th decimal) compared to the submission with raw floats.

## My Code

```python
import re
from fractions import Fraction

def process_fractions_dynamic(row, target_col="prediction"):
    text_to_process = row.get(target_col, "")
    if not isinstance(text_to_process, str):
        return str(text_to_process)

    # Standard unicode map
    fraction_lookup = {
        (1, 2): "½", (1, 3): "⅓", (2, 3): "⅔",
        (1, 4): "¼", (3, 4): "¾",
        (1, 5): "⅕", (2, 5): "⅖", (3, 5): "⅗", (4, 5): "⅘",
        (1, 6): "⅙", (5, 6): "⅚",
        (1, 8): "⅛", (3, 8): "⅜", (5, 8): "⅝", (7, 8): "⅞"
    }

    def replacer(match):
        full_str = match.group(0)
        try:
            val = float(full_str)
            integer_part = int(val)
            decimal_part = val - integer_part
            if decimal_part < 0.0001:
                return str(integer_part)
            frac = Fraction(decimal_part).limit_denominator(12)
            unicode_frac = fraction_lookup.get((frac.numerator, frac.denominator))
            if unicode_frac:
                if integer_part == 0:
                    return unicode_frac
                else:
                    return f"{integer_part} {unicode_frac}"
            return full_str
        except ValueError:
            return full_str

    processed_text = re.sub(r'\b\d+\.\d+\b', replacer, text_to_process)
    return processed_text
```

## Queries

1. **Metric Sensitivity:** Is the evaluation metric sensitive enough that correcting 0.33 (4 chars) to ⅓ (1 char) results in a score change too small to see on the public LB?
2. **Formatting:** Does the ground truth use a space between the integer and the fraction (e.g., 2 ½) or are they concatenated (2½)?
3. **Normalization:** Is there a hidden normalization step in the metric that might be converting ½ back to numbers or ignoring these differences?

---

## Comments (8)

### MPWARE · 23rd · Posted 2 months ago · 3 upvotes

It's similar for me the LB remains the same with or without floats to fractions conversion. However, if I sort public LB by score then I can see it's a bit better for the submission with fractions conversion. @hrithik22122 Is it the same for you? If 2 submissions are strictly equal then the first one (oldest) should be the first. Otherwise it's sorted by best score (even if it displays only a single digit as far as I know)

Second, impact for floats to fractions conversion on geometric_mean is quite low on a single fold OOF for me:
- Floats + limited fractions in ground truth: 45.53 (we've some fractions already in ground truth)
- Fractions only in ground truth: 44.22

Let's wait for the official voice of organizer. There are for sure other reasons for such a big gap between CV / LB we need to discover.

---

### emoji_people耶✌ · 16th · Posted 2 months ago · 1 upvote

lol, yes, decimal places aren't shown, but the submission clearly reflects the actual values of the three same scores.

---

### Hrithik Reddy (Topic Author) · 1st · Posted 2 months ago · 2 upvotes

Nah, when I sort it, my first submission (one without fraction post processing) comes up first. I was expecting an LB increase of around 0.2–0.6 because the penalty for raw decimals should be massive:
- **BLEU:** A mismatch like 13.3333 vs 13 ⅓ means zero overlap for that token.
- **chRF++:** The character edit distance between 13.3333 (7 chars) and 13 ⅓ (3-4 chars) is very large.

---

### Adam Anderson (Competition Host) · Posted 2 months ago · 4 upvotes

The ground truth uses a space between the integer and the fraction (e.g., **2 ½**). Let me put it this way, there are no instances of '/' in either the translation or transliteration, this goes for both the public and private evaluation data.

---

### emoji_people耶✌ · 16th · Posted 2 months ago · 0 votes

Oh, this is really a highly potential point, I can try it again tomorrow. Thanks

---

### Hrithik Reddy (Topic Author) · 1st · Posted 2 months ago · 0 votes

Thanks, this is Huge

---

### Hrithik Reddy (Topic Author) · 1st · Posted 2 months ago · 1 upvote

With and without space has the same LB

---

### Angantyr · Posted 2 months ago · 2 upvotes

If the test set is similar to the train.csv set, then it will matter for ca. 38% of the transliterations / ca. 33% of translations. For those that it will, it won't give a large impact, since in most cases fractions account for less than 5% of words.

```python
number_of_fractions = train.loc[:,'transliteration'].apply(lambda row: len(re.findall(r'\b([0-9]+\.33[3]*|[0-9]+\.5|\.25|[0-9]+\.75)\b', row)))
number_of_words = train.loc[:,'transliteration'].apply(lambda row: len(re.findall(r'\b([\w\-\.]+)\b', row)))
fraction_to_words_ratio = number_of_fractions/number_of_words
```

I haven't consulted the metrics so I can't give the estimates of how they would change but this would be my guess as to why the observed changes are not very impactful.
