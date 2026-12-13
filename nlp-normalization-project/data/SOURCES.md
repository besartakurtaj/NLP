# Corpus sources and annotation

## Original material

The generated posts and the 24-post challenge were created for this project. Generation rules, template families, and the seed are in `corpus.py`. The synthetic clean-to-noisy pairs supervise the neural edit model.

## Real forum comments

The project includes 330 English Reddit comments from the simplified GoEmotions dataset distributed by Google Research. The local JSON file is the frozen sample used by every reproduction. It retains source IDs, original emotion labels, trimmed comment text, upstream splits, project splits, and normalization references. [GoEmotions paper](https://aclanthology.org/2020.acl-main.372/) · [Training source](https://github.com/google-research/google-research/blob/master/goemotions/data/train.tsv) · [Test source](https://github.com/google-research/google-research/blob/master/goemotions/data/test.tsv)

| Local split | Upstream split | Comments | Use |
|---|---|---:|---|
| `forum_train` | train | 160 | Fit the additional sentiment examples, lexical context counts and expansion rules |
| `forum_dev` | train | 40 | Select decoder margins by reference word error rate |
| `reddit` | test | 130 | Final evaluation, including 20 pilot comments |

The sample is balanced within each split. Selection favored short classroom-friendly comments with a single emotion, both conventional spellings and informal variants. Additional comments were screened using familiar English vocabulary and reviewed for classroom suitability. Some naturally noisy examples were selected specifically to cover shorthand and spelling errors. The result is a curated sample and its noise rate need not match Reddit overall. The training and development subsets use distinct comments from the upstream training file. The held-out test preserves the upstream test boundary. The report also gives results for the 110 comments added after the original pilot.

Admiration, gratitude, and joy map to positive. Annoyance, disappointment, disapproval, and sadness map to negative. These polarity labels are a project mapping of the published emotion labels. The source label can be ambiguous without the surrounding discussion.

The project supplied the normalization references. Common shorthand received draft expansions, followed by contextual corrections for ambiguous forms, spelling errors, and missing apostrophes. For example, the intended reading of an acronym may differ from a homophone in another sentence. References generally preserve wording, punctuation and emoticons. Evaluation compares lowercase word sequences. Exact restoration of punctuation or capitalization is outside that metric. No additional noise was generated for the real comments.

Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., and Ravi, S. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. Proceedings of ACL, 4040–4054. [Dataset card](https://huggingface.co/datasets/google-research-datasets/go_emotions) · [Source repository license](https://github.com/google-research/google-research/blob/master/LICENSE)

The source repository's Apache License 2.0 is included as `APACHE-2.0.txt`.
