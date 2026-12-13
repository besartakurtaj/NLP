# Corpus-Driven Normalization of Noisy User-Generated Text for Downstream NLP Tasks

## Abstract

This project tests whether normalizing informal English improves downstream sentiment classification. A rule layer expands abbreviations and slang and collapses repeated letters. A neural noisy-channel decoder ranks spelling candidates using a learned character-edit likelihood and a corpus-based context prior. On 288 held-out, template-generated posts, the neural hybrid reduced word error rate from 18.34% to 2.36% and increased accuracy by 30.21 percentage points with a fixed classifier trained on clean text. With matching preprocessing at train and test time, the hybrid increased accuracy by 28.47 percentage points relative to the corresponding raw pipeline. On the 24-post hand-written challenge, it increased accuracy by 20.83 percentage points with the fixed classifier.

On 130 real Reddit comments, the classifier trained on clean template posts scored 50.77% on raw input. Training the same classifier architecture with 160 additional real comments yielded 80.00% on that same raw input. With the latter classifier held fixed, the forum-adapted neural normalizer yielded 77.69%.

## Research question

How much does lexical normalization change positive/negative sentiment accuracy, and does a word-conditioned neural edit model improve on a global-frequency edit model?

## Corpus

The controlled corpus uses profanity-free English forum-style examples. It contains 864 posts generated from original templates about apps, games, courses, and similar topics. Each record has an input post, a clean reference, and a sentiment label. The generator applies abbreviations, letter deletion, repetition, adjacent transposition, and substitution. It often targets the main opinion word so the experiment probes sentiment-bearing noise.

The splits contain 432 training, 144 development, and 288 test posts. They are balanced by sentiment. Each sentence pattern belongs to one split. Canonical domain and sentiment vocabulary is intentionally shared, but each generated canonical-word/spelling-variant pair belongs to a single split. The generated corpus is deterministic with seed 47. A separate balanced set of 24 manually written posts examines topics and sentence structures beyond the templates.

## Method

1. **Raw baseline.** Use the input as written.
2. **Rules only.** Expand forms such as `tbh` and `rn`, and collapse long runs of a character when the training vocabulary identifies one standard spelling.
3. **Frequency channel.** After rules, consider candidates within one supported spelling operation and score each candidate using the global distribution of spelling operations estimated from training data.
4. **Neural channel.** Replace the global edit distribution with a multilayer perceptron containing a 24-unit tanh hidden layer. It predicts five operation probabilities from letter frequencies, first/last letter, length, and character diversity. Training minimizes weighted cross-entropy over observed clean-to-noisy edit pairs.
5. **Clean reference.** Feed the reference text into the sentiment model as an additional comparison.

For a candidate clean word *c*, the decoder ranks by `log P(noisy | c) + log P(c | context)`. The edit likelihood sums over possible edits weighted by the learned operation probabilities, with edit outcomes treated as equally likely within an operation. The context prior interpolates training unigram and smoothed left/right bigram probabilities. Both channel variants keep known words unchanged and can abstain when the winning score has a small lead. Development-set word error rate selected score margins of 1.5 for the frequency channel and 1.5 for the neural channel. The test and challenge sets were used for evaluation.

The sentiment classifier uses TF-IDF word unigrams and bigrams with L2-regularized logistic regression. The **fixed classifier** is trained on clean training references once, then reused for every input condition, isolating the effect of preprocessing at inference. The **matched pipeline** fits one classifier per input condition using that condition's training representation. All scores compare the same held-out posts within each set.

## Results on held-out template posts

Word error rate is total word-level edit distance divided by the reference word count. Exact match is the fraction of posts whose word sequences match the reference. Both measurements ignore punctuation and case. There were 233 noisy posts and 55 posts that already matched the reference.

| Method | Word error rate | Exact match | Exact match on noisy posts | Clean posts preserved |
|---|---:|---:|---:|---:|
| Raw noisy text | 18.34% | 19.10% | 0.00% | 100.00% |
| Rules only | 8.83% | 30.90% | 14.59% | 100.00% |
| Rules + frequency channel | 2.32% | 80.90% | 80.69% | 81.82% |
| Rules + neural channel | 2.36% | 79.86% | 79.40% | 81.82% |

### Fixed sentiment classifier

| Method | Accuracy | Macro F1 | Change vs. raw (pp) | Fixed / harmed predictions |
|---|---:|---:|---:|---:|
| Raw noisy text | 69.79% | 0.6676 | +0.00 | 0 / 0 |
| Rules only | 69.79% | 0.6676 | +0.00 | 0 / 0 |
| Rules + frequency channel | 99.65% | 0.9965 | +29.86 | 86 / 0 |
| Rules + neural channel | 100.00% | 1.0000 | +30.21 | 87 / 0 |
| Clean reference | 100.00% | 1.0000 | +30.21 | 87 / 0 |

### Sentiment classifier with matched training and test preprocessing

| Method | Accuracy | Macro F1 | Change vs. raw (pp) | Fixed / harmed predictions |
|---|---:|---:|---:|---:|
| Raw noisy text | 71.53% | 0.7126 | +0.00 | 0 / 0 |
| Rules only | 70.14% | 0.6996 | -1.39 | 5 / 9 |
| Rules + frequency channel | 99.65% | 0.9965 | +28.12 | 82 / 1 |
| Rules + neural channel | 100.00% | 1.0000 | +28.47 | 82 / 0 |
| Clean reference | 100.00% | 1.0000 | +28.47 | 82 / 0 |

Macro F1 averages the positive and negative class F1 values. The final column counts raw errors corrected and raw correct predictions lost, respectively. Against the frequency-channel ablation, the neural channel changed fixed-classifier accuracy by +0.35 percentage points and word error rate by +0.04 percentage points.

## Hand-written challenge

| Method | Word error rate | Exact match | Exact match on noisy posts | Clean posts preserved |
|---|---:|---:|---:|---:|
| Raw noisy text | 17.90% | 16.67% | 0.00% | 100.00% |
| Rules only | 6.11% | 41.67% | 30.00% | 100.00% |
| Rules + frequency channel | 4.80% | 62.50% | 65.00% | 50.00% |
| Rules + neural channel | 4.37% | 62.50% | 65.00% | 50.00% |

### Fixed sentiment classifier

| Method | Accuracy | Macro F1 | Change vs. raw (pp) | Fixed / harmed predictions |
|---|---:|---:|---:|---:|
| Raw noisy text | 58.33% | 0.4958 | +0.00 | 0 / 0 |
| Rules only | 66.67% | 0.6250 | +8.33 | 2 / 0 |
| Rules + frequency channel | 79.17% | 0.7822 | +20.83 | 5 / 0 |
| Rules + neural channel | 79.17% | 0.7822 | +20.83 | 5 / 0 |
| Clean reference | 79.17% | 0.7822 | +20.83 | 5 / 0 |

### Sentiment classifier with matched training and test preprocessing

| Method | Accuracy | Macro F1 | Change vs. raw (pp) | Fixed / harmed predictions |
|---|---:|---:|---:|---:|
| Raw noisy text | 66.67% | 0.6643 | +0.00 | 0 / 0 |
| Rules only | 70.83% | 0.7037 | +4.17 | 2 / 1 |
| Rules + frequency channel | 79.17% | 0.7822 | +12.50 | 6 / 3 |
| Rules + neural channel | 79.17% | 0.7822 | +12.50 | 6 / 3 |
| Clean reference | 79.17% | 0.7822 | +12.50 | 6 / 3 |

## Real Reddit comments

The evaluation uses 130 short comments from the GoEmotions test split, balanced by sentiment. A separate 160 training comments and 40 development comments come from the upstream training split. The sample was selected for classroom-friendly language and includes a mix of informal forms and conventional spellings. Project references standardize shorthand and spelling while preserving each comment's intended wording. The sentiment labels map admiration, gratitude, and joy to positive, and annoyance, disappointment, disapproval, and sadness to negative. Contributors to GoEmotions supplied the emotion labels. The final test includes the 20 comments from the original pilot. The new comments are also scored separately below. [GoEmotions dataset](https://github.com/google-research/google-research/tree/master/goemotions)

### Transfer from the template corpus

| Method | Word error rate | Exact match | Exact match on noisy posts | Clean posts preserved |
|---|---:|---:|---:|---:|
| Raw noisy text | 7.01% | 72.31% | 0.00% | 100.00% |
| Rules only | 5.15% | 76.15% | 13.89% | 100.00% |
| Rules + frequency channel | 12.89% | 41.54% | 11.11% | 53.19% |
| Rules + neural channel | 10.31% | 52.31% | 11.11% | 68.09% |

| Method | Accuracy | Macro F1 | Change vs. raw (pp) | Fixed / harmed predictions |
|---|---:|---:|---:|---:|
| Raw noisy text | 50.77% | 0.3502 | +0.00 | 0 / 0 |
| Rules only | 50.77% | 0.3502 | +0.00 | 0 / 0 |
| Rules + frequency channel | 50.77% | 0.3627 | +0.00 | 1 / 1 |
| Rules + neural channel | 50.77% | 0.3627 | +0.00 | 1 / 1 |
| Clean reference | 50.77% | 0.3502 | +0.00 | 0 / 0 |

With training restricted to the template corpus, normalization left accuracy unchanged at the reported precision. The classifier predicted positive for 127 of 130 normalized comments, including 63 labeled negative.

### Training with real comments

The next comparison holds one sentiment classifier fixed across all rows. It was trained on the clean references of the template training set plus the 160 forum training comments. Comparing its raw-input score with the raw-input score above isolates the effect of adding real classifier training examples. Comparing rows within the table isolates the effect of changing preprocessing.

The adapted normalizer adds word and context counts from real training references. It also learns shorthand expansions from aligned training pairs. It accepts a new expansion after two distinct posts agree, provided the source token never appears in a training forum reference and has no competing aligned expansion. The character-edit network still learns its operation probabilities from the generated training pairs. The 40 forum development comments select the two decoding thresholds. This experiment learned 10 shorthand rules.

| Preprocessing | Word error rate | Sentiment accuracy | Macro F1 | Net change (pp) | Fixed / harmed |
|---|---:|---:|---:|---:|---:|
| Raw | 7.01% | 80.00% | 0.7996 | +0.00 | 0 / 0 |
| Original neural | 10.31% | 76.92% | 0.7690 | -3.08 | 6 / 10 |
| Adapted rules | 2.37% | 77.69% | 0.7766 | -2.31 | 1 / 4 |
| Adapted frequency | 2.37% | 77.69% | 0.7766 | -2.31 | 1 / 4 |
| Adapted neural | 2.37% | 77.69% | 0.7766 | -2.31 | 1 / 4 |
| Reference | 0.00% | 79.23% | 0.7920 | -0.77 | 3 / 4 |

| Subset | Comments | Raw accuracy | Adapted neural accuracy |
|---|---:|---:|---:|
| Lexically noisy | 36 | 80.56% | 72.22% |
| Already clean | 94 | 79.79% | 79.79% |
| New since pilot | 110 | 78.18% | 77.27% |

The forum development set selected a margin of 8 for neural decoding. After the rules ran, the decoder changed the word sequence of 0 additional test comments. The rules-only row shows how much of the lexical improvement came from those rules.

The adapted neural pipeline corrected 1 raw sentiment errors and lost 4 previously correct predictions. Its paired accuracy difference was -2.31 percentage points. A 5,000-resample paired bootstrap over these comments gave a descriptive 95% interval of [-6.15, +0.77] points. The sample favors short comments and selected vocabulary. The interval describes variation within this sample and cannot account for selection bias.

### Real comments whose sentiment prediction changed

| Input | Adapted neural output | Raw prediction | New prediction | Source label |
|---|---|---|---|---|
| I guess some people just hate fun, lol | I guess some people just hate fun, laughing out loud | negative | positive | negative |
| yea I was gonna say that looks pretty good to me | yea I was going to say that looks pretty good to me | positive | negative | positive |
| Nah I dont think the panthers are good enough | No I don't think the panthers are good enough | positive | negative | negative |
| Lol it's a public sidewalk, I wouldn't call it their set | Laughing out loud it's a public sidewalk, I wouldn't call it their set | negative | positive | negative |
| Quite enjoying this tbh | Quite enjoying this to be honest | positive | negative | positive |

Expanding an abbreviation can restore a meaningful cue or give a familiar word a different weight. The features include pairs of neighboring words, so expanding one token can change several features at once.

## Error analysis

| Example | Noisy input | Rules output | Neural output | Reference |
|---|---|---|---|---|
| Spelling recovered (test-01-p-02, positive → positive, label positive) | Anyone else find the guide this elpful td? | Anyone else find the guide this elpful today? | Anyone else find the guide this helpful today? | Anyone else find the guide this helpful today? |
| Unresolved spelling (test-01-p-10, positive → positive, label positive) | unyone else find the guie this smooth td? | unyone else find the guie this smooth today? | unyone else find the guide this smooth today? | Anyone else find the guide this smooth today? |
| Sentiment corrected (test-01-n-01, positive → negative, label negative) | Anyone else find the tool this confusinj td? | Anyone else find the tool this confusinj today? | Anyone else find the tool this confusing today? | Anyone else find the tool this confusing today? |
| Sentiment error even on clean text (challenge-06, positive → positive, label negative) | The signup seemed smiple, but it failed three times. | The signup seemed smiple, but it failed three times. | The signup seemed simple, but it failed three times. | The signup seemed simple, but it failed three times. |

Spelling recovery and sentiment classification are distinct outcomes. A corrected word can restore an opinion feature, while syntactic negation and mixed sentiment can still confuse a classifier that uses short word features. Inspect `results/predictions.csv` for every case and `results/metrics.json` for confusion matrices in negative, positive order.

## Limitations

The template corpus is synthetic. The handcrafted challenge is small and should be read as a descriptive stress test. Shared canonical vocabulary and direct opinion cues make the main experiment easier than a real forum setting. Both spelling decoders are restricted to a training-derived vocabulary and one edit; they can miss unseen words, context-sensitive abbreviations, real-word typos, and multiple simultaneous edits. The experiment studies English binary sentiment only. Its measured changes apply to these datasets and classifiers.

## References

- Demszky, D., et al. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL. [ACL Anthology](https://aclanthology.org/2020.acl-main.372/)
- Brill, E., and Moore, R. C. (2000). An Improved Error Model for Noisy Channel Spelling Correction. ACL. [ACL Anthology](https://aclanthology.org/P00-1037/)
- Han, B., and Baldwin, T. (2011). Lexical Normalisation of Short Text Messages: Makn Sens a #twitter. ACL. [ACL Anthology](https://aclanthology.org/P11-1038/)
- Baldwin, T., and Li, Y. (2015). An In-depth Analysis of the Effect of Text Normalization in Social Media. NAACL. [ACL Anthology](https://aclanthology.org/N15-1045/)
