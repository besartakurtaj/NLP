"""Build a reproducible parallel corpus from original English forum-style text."""
from dataclasses import dataclass
import json
from pathlib import Path
import random

from textops import EDIT_NAMES, edits, tokens

SEED = 47
TOPICS = ("app", "update", "course", "website", "game", "guide", "service", "tool")
OPINIONS = {
    "positive": (
        "excellent helpful pleasant reliable impressive enjoyable wonderful clear "
        "simple smooth useful great lovely practical friendly brilliant rewarding refreshing"
    ).split(),
    "negative": (
        "confusing unreliable frustrating disappointing slow awkward tedious messy "
        "unhelpful difficult clumsy boring poor irritating unstable unclear limited unpleasant"
    ).split(),
}

# The domain nouns and opinion words are shared deliberately. Sentence patterns are split.
TEMPLATES = {
    "train": (
        "I think this {topic} is {opinion}.",
        "For me, the {topic} felt {opinion} today.",
        "My first impression was that the {topic} was {opinion}.",
        "To be honest, I found the {topic} really {opinion}.",
        "I tried the {topic} today and honestly it was {opinion}.",
        "The {topic} seems {opinion} to me right now.",
        "Just used the {topic} and it was pretty {opinion}.",
        "In my opinion, that experience felt {opinion}.",
        "The latest {topic} was surprisingly {opinion}.",
        "After a week with the {topic}, I would call it {opinion}.",
        "My friends and I agreed that the {topic} was {opinion}.",
        "By the way, I thought the {topic} was {opinion}.",
    ),
    "dev": (
        "Is it just me or is this {topic} really {opinion}?",
        "I tried the {topic} again today. Still {opinion}.",
        "About the {topic}, my review is simple: it felt {opinion}.",
        "After checking the {topic}, I thought it looked {opinion}.",
    ),
    "test": (
        "Anyone else find the {topic} this {opinion} today?",
        "Finally got to try the {topic}. It is {opinion} in my opinion.",
        "One word for this {topic}? {opinion}!",
        "After the first session, the {topic} felt pretty {opinion}.",
        "I wanted to share how {opinion} this {topic} was.",
        "My take after using the {topic} today: really {opinion}.",
        "By the way, the {topic} turned out to be {opinion}.",
        "Checked the {topic} this morning and found it surprisingly {opinion}.",
    ),
}

# This rule list is fixed in advance. Phrases are replaced longest-first.
SLANG = {
    "tbh": "to be honest", "imo": "in my opinion", "btw": "by the way",
    "u": "you", "ur": "your", "r": "are", "thx": "thanks", "pls": "please",
    "bc": "because", "rn": "right now", "td": "today", "rly": "really",
    "ppl": "people", "b4": "before", "kinda": "kind of", "gonna": "going to",
    "idk": "I do not know", "w/": "with",
}
GENERATOR_SLANG = {
    tuple(clean.lower().split()): noisy for noisy, clean in SLANG.items()
    if noisy not in {"w/", "u", "ur", "r"}
}

# Separately written stress test. Deliberate mixtures include negation and new topics.
CHALLENGE = (
    ("positive", "tbh ur playlist made the whole ride enjyoable.",
     "to be honest your playlist made the whole ride enjoyable."),
    ("negative", "The map kept sending me back. Rly frustating.",
     "The map kept sending me back. Really frustrating."),
    ("positive", "thx, the clues were clearr and I solved it at last!",
     "thanks, the clues were clear and I solved it at last!"),
    ("negative", "The first two pages are fine but the rest is messsy.",
     "The first two pages are fine but the rest is messy."),
    ("positive", "This checklist is soo useful rn.",
     "This checklist is so useful right now."),
    ("negative", "The signup seemed smiple, but it failed three times.",
     "The signup seemed simple, but it failed three times."),
    ("positive", "I can finally read the schedule. It is much cleaer.",
     "I can finally read the schedule. It is much clearer."),
    ("negative", "pls check the sound. This is not enjyoable at all.",
     "please check the sound. This is not enjoyable at all."),
    ("positive", "btw the teacher gave a rly helpful answer.",
     "by the way the teacher gave a really helpful answer."),
    ("negative", "The edit screen is awkard w/ a small phone.",
     "The edit screen is awkward with a small phone."),
    ("positive", "idk who wrote that guide but the examples are brillaint.",
     "I do not know who wrote that guide but the examples are brilliant."),
    ("negative", "The next page takes forever to load, so slooow.",
     "The next page takes forever to load, so slow."),
    ("positive", "Even the tricky steps felt smoooth after the video.",
     "Even the tricky steps felt smooth after the video."),
    ("negative", "Not rly impressed. Half of my settings disappeared.",
     "Not really impressed. Half of my settings disappeared."),
    ("positive", "That little note was a lovley surprise.",
     "That little note was a lovely surprise."),
    ("negative", "The preview was kinda confusing and I had to start over.",
     "The preview was kind of confusing and I had to start over."),
    ("positive", "Your reply was friendlyy and answered both questions.",
     "Your reply was friendly and answered both questions."),
    ("negative", "The refresh is unrelaible on my tablet.",
     "The refresh is unreliable on my tablet."),
    ("positive", "imo this puzzle has an excelent final level.",
     "in my opinion this puzzle has an excellent final level."),
    ("negative", "I wanted a prctical guide but found a long list of menus.",
     "I wanted a practical guide but found a long list of menus."),
    ("positive", "Great work! The new search saves time.",
     "Great work! The new search saves time."),
    ("negative", "This course guide is confusing and the examples are unclear.",
     "This course guide is confusing and the examples are unclear."),
    ("positive", "I thought the new layout would be difficult, but it feels simple.",
     "I thought the new layout would be difficult, but it feels simple."),
    ("negative", "It looks lovely, but I still cannot submit a reply.",
     "It looks lovely, but I still cannot submit a reply."),
)


@dataclass(frozen=True)
class Record:
    id: str
    split: str
    template: str
    label: str
    raw: str
    clean: str
    pairs: tuple[tuple[str, str, str], ...] = ()
    original_pilot: bool = False


def spelling_options(vocabulary):
    """Assign each (canonical word, spelling variant) exclusively to one split."""
    rng = random.Random(SEED)
    result = {}
    for word in sorted(word for word in vocabulary if len(word) >= 4):
        assigned = set()
        for operation in EDIT_NAMES[1:]:
            variants = sorted(set(edits(word, operation)) - vocabulary - assigned)
            assigned.update(variants)
            rng.shuffle(variants)
            for i, variant in enumerate(variants):
                split = "train" if i % 5 < 3 else ("dev" if i % 5 == 3 else "test")
                result.setdefault((word, split), {}).setdefault(operation, []).append(variant)
    return result


def corrupt(clean, opinion, split, rng, options):
    reference = tokens(clean)
    lowered = [token.lower() for token in reference]
    slang_spans = {}
    for index in range(len(lowered)):
        for phrase in sorted(GENERATOR_SLANG, key=len, reverse=True):
            if tuple(lowered[index:index + len(phrase)]) == phrase:
                slang_spans[index] = (phrase, GENERATOR_SLANG[phrase])
                break
    slang_occupied = {i for index, (phrase, _) in slang_spans.items()
                      for i in range(index, index + len(phrase))}
    eligible = [i for i, word in enumerate(lowered)
                if (word, split) in options and i not in slang_occupied]
    selected = set()
    if eligible and rng.random() < .72:
        opinion_index = lowered.index(opinion)
        eligible_context = [index for index in eligible if index != opinion_index]
        if opinion_index in eligible and (not eligible_context or rng.random() < .85):
            selected.add(opinion_index)
        else:
            selected.add(rng.choice(eligible))
        other = [index for index in eligible_context if index not in selected]
        if other and rng.random() < .22:
            selected.add(rng.choice(other))

    noisy = []
    pairs = []
    index = 0
    while index < len(reference):
        word = lowered[index]
        if index in slang_spans and rng.random() < .76:
            phrase, replacement = slang_spans[index]
            noisy.append(replacement)
            index += len(phrase)
            continue
        if index in selected:
            candidates = options[word, split]
            weights = {"delete": 4, "repeat": 3, "swap": 4, "replace": 2}
            operation = rng.choices(list(candidates), [weights[key] for key in candidates])[0]
            replacement = rng.choice(candidates[operation])
            # Keep the outer letters of short words intact when substituting.
            if (operation == "replace" and len(word) <= 4 and
                    (word[0] != replacement[0] or word[-1] != replacement[-1])):
                operation, replacement = "keep", word
            pairs.append((word, replacement, operation))
            noisy.append(replacement)
        else:
            if word.isascii() and word.isalpha() and len(word) >= 3:
                pairs.append((word, word, "keep"))
            noisy.append(reference[index])
        index += 1

    # Use conventional spaces while leaving message punctuation intact.
    raw = " ".join(noisy)
    for mark in ",.!?:":
        raw = raw.replace(" " + mark, mark)
    return raw, tuple(pairs)


def build_corpus():
    rng = random.Random(SEED)
    vocabulary = {
        word.lower()
        for templates in TEMPLATES.values()
        for template in templates
        for word in tokens(template.format(topic="app", opinion="great"))
        if word.isascii() and word.isalpha()
    }
    vocabulary.update(TOPICS)
    vocabulary.update(word for opinions in OPINIONS.values() for word in opinions)
    options = spelling_options(vocabulary)

    for split, templates in TEMPLATES.items():
        for i, template in enumerate(templates, 1):
            topic_order = list(TOPICS)
            rng.shuffle(topic_order)
            for label, opinions in OPINIONS.items():
                for j, opinion in enumerate(opinions):
                    clean = template.format(topic=topic_order[j % len(TOPICS)], opinion=opinion)
                    raw, pairs = corrupt(clean, opinion, split, rng, options)
                    yield Record(f"{split}-{i:02}-{label[0]}-{j+1:02}", split,
                                 f"{split}-{i:02}", label, raw, clean, pairs)
    for i, (label, raw, clean) in enumerate(CHALLENGE, 1):
        yield Record(f"challenge-{i:02}", "challenge", "", label, raw, clean)
    forum_path = Path(__file__).parent / "data" / "goemotions_sample.json"
    for item in json.loads(forum_path.read_text(encoding="utf-8")):
        yield Record(f"reddit-{item['id']}", item["split"], "", item["label"],
                     item["raw"], item["clean"], original_pilot=item["original_pilot"])
