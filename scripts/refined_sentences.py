"""Segment sampled reviews, mask names/titles, and retain explicit evaluative cues."""
import json
import random
import re
from collections import Counter

import numpy as np
import pandas as pd
import spacy
from spacy.lang.en.stop_words import STOP_WORDS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from refined_models import NER
from refined_sample import DATA, OUT, SEED
from refined_sentiment import Sentiment

# Expressed judgment and craft adjectives. Narrative emotion by itself does not qualify.
JUDGMENT = re.compile(r"""\b(?:good|great|best|better|bad|worse|worst|poor(?:ly)?|terribl\w*|horribl\w*|awful\w*|
amazing|astonishing|incredible|superb|master(?:piece|ful\w*)|beautiful\w*|excellent|exceptional|brilliant\w*|
wonderful\w*|fantastic|inspired|engrossing|compelling|riveting|captivating|engaging|absorbing|gripping|
clever\w*|smart(?:ly)?|witty|hilarious|laughable|cheesy|stupid\w*|ridiculous\w*|pathetic|absurd|
dull|boring|tedious|tiresome|forgettable|unforgettable|memorable|mediocre|flat|uneven|wooden|
convincing|unconvincing|believable|unbelievable|contrived|predictable|unpredictable|clich[eé]\w*|
original|unoriginal|overrated|underrated|overblown|overwrought|overlong|underdeveloped|underwritten|
lacklust\w*|lame|pointless|disappoint\w*|impressive|unimpressive|breathtaking|stunning|gorgeous|
unnecessary|uninteresting|interesting|moving|heartwarming|heartbreaking|touching|poignant|
funny|unfunny|entertaining|enjoyable|fascinating|effective(?:ly)?|ineffective|magnificent|perfect\w*|
amateurish|clumsy|brutish|monotonous|powerful|flawless|formulaic|corny|disjointed|mesmeri[sz]ing|
slow[- ]paced|fast[- ]paced|over[- ](?:acted|produced|directed)|well[- ](?:acted|written|made|directed|paced|developed|shot)|
too\s+(?:slow|fast|long|short|loud|much)|(?:waste|worth)\s+(?:of\s+)?(?:my\s+|your\s+)?time)\b""", re.I | re.X)
OPINION = re.compile(r"\b(?:I|we)\s+(?:(?:really|absolutely|simply|personally|thoroughly|particularly|did(?:n't| not))\s+){0,2}(?:enjoy\w*|lov(?:e|ed)|hat(?:e|ed)|lik(?:e|ed)|dislik\w*|admir\w*|appreciat\w*|recommend\w*|laughed|cried|was bored|could(?:n't| not) stand)\b|\b(?:kept me|made me (?:laugh|cry|feel)|worth (?:seeing|watching)|a must[- ]see|waste of (?:money|time))\b", re.I)
FILM_TARGET = re.compile(r"\b(?:film|movie|actor|actress|acting|performance|cast|characteri[sz]ation|writing|dialogue|script|screenplay|direction|director|directing|cinematography|photography|visuals|score|soundtrack|pacing|editing|costumes?|effects|animation|storyline|plot|comedy|humou?r|atmosphere|ending)s?\b", re.I)
PLOT_IDIOM = re.compile(r"\b(?:bad|good) (?:guys?|cops?|news|luck|deeds?|graces)|\bgreat (?:grand|depression|war|britain)|\bgood (?:morning|evening|night|friend)|\bbest (?:friend|man)|\boriginal(?:ly)? (?:plan|owner)", re.I)
RATING_ONLY = re.compile(r"^(?:.{0,10}\b)?(?:\d+\s*(?:/|out of)\s*\d+|\*{1,10})(?:\s*stars?)?[.! ]*$", re.I)


def judgment_reason(sentence, analyzer):
    words = sentence.split()
    if len(words) < 4 or len(words) > 100 or RATING_ONLY.match(sentence):
        return "length_or_rating"
    t = PLOT_IDIOM.sub(" ", sentence)
    if JUDGMENT.search(t) or OPINION.search(t):
        return "explicit_evaluation"
    if FILM_TARGET.search(t) and abs(analyzer.polarity_scores(t)["compound"]) >= .50:
        return "evaluated_film_term"
    return "no_evaluation_cue"


def pattern(names, insensitive=False):
    alts = sorted(set(names), key=lambda n: (-len(n), n))
    if not alts:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, alts)) + r")(?!\w)", re.I if insensitive else 0)


def metadata_masks(meta):
    raw = re.sub(r"\s*\(\d{4}(?:[-–]\d*)?\)\s*$", "", str(meta.get("title") or "")).strip()
    names = list(re.findall(r"\(([^()]*)\)", raw))
    raw = re.sub(r"\s*\([^()]*\)", "", raw).strip()
    names.append(raw)
    titles = set()
    ambiguous = []
    for title in names:
        title = re.sub(r"^a\.?k\.?a\.?\s*", "", title.strip(), flags=re.I)
        title = re.sub(r"^(.+),\s*(The|A|An)$", r"\2 \1", title, flags=re.I)
        if not title:
            continue
        if title.lower() in STOP_WORDS or len(title) <= 2:
            # Protect ordinary pronouns and function words. Handle the title in quotes.
            ambiguous.extend('"' + t + '"' for t in [title, title.upper()])
        else:
            titles.add(title)
    people = set()
    surnames = set()
    for field in ["directedBy", "starring"]:
        for name in (meta.get(field) or "").split(","):
            name = " ".join(name.split())
            if len(name.split()) > 1:
                people.add(name)
                surname = name.split()[-1]
                if len(surname) >= 3 and surname[0].isupper() and surname.lower() not in STOP_WORDS:
                    surnames.add(surname)
    return pattern(titles | set(ambiguous), True), pattern(people, True), pattern(surnames)


def generate():
    selected = pd.read_json(OUT / "selected_reviews.jsonl.gz", lines=True)
    movies = set(selected.item_id)
    masks = {}
    with (DATA / "raw/metadata.json").open() as f:
        for line in f:
            meta = json.loads(line)
            if meta["item_id"] in movies:
                masks[meta["item_id"]] = metadata_masks(meta)
    nlp = spacy.load(NER, enable=["tok2vec", "ner"])
    nlp.add_pipe("sentencizer", first=True)
    ner_counts = Counter()
    analyzer = SentimentIntensityAnalyzer()
    records = []
    for r, doc in zip(selected.itertuples(index=False), nlp.pipe(selected.text, batch_size=64)):
        title, full, surname = masks.get(r.item_id, (None, None, None))
        for si, span in enumerate(doc.sents):
            raw = span.text.strip()
            reason = judgment_reason(raw, analyzer)
            keep = reason in {"explicit_evaluation", "evaluated_film_term"}
            masked = ""
            if keep:
                # Prefer explicit metadata matches and merge overlapping entity spans.
                ranges = []
                for rx, label in [(title, "TITLE"), (full, "PERSON"), (surname, "PERSON")]:
                    if rx:
                        ranges.extend((m.start(), m.end(), label) for m in rx.finditer(span.text))
                for ent in span.ents:
                    if ent.label_ in {"PERSON", "WORK_OF_ART"}:
                        ranges.append((ent.start_char-span.start_char, ent.end_char-span.start_char, "PERSON" if ent.label_=="PERSON" else "TITLE"))
                end = 0
                out = []
                for a, b, label in sorted(ranges, key=lambda z: (z[0], -z[1])):
                    if a < end:
                        continue
                    out.extend([span.text[end:a], "[NAME]" if label == "PERSON" else "[TITLE]"])
                    ner_counts[label] += 1
                    end = b
                masked = "".join(out) + span.text[end:]
            records.append((r.item_id, r.review_id, si, raw, keep, reason, masked))
    df = pd.DataFrame(records, columns=["item_id","review_id","sentence_id","text","keep","filter_reason","masked_text"])
    df.to_json(OUT / "screening.jsonl.gz", lines=True, orient="records")
    # Stratified blind filter audit with exact group denominators available in screening.
    blind = pd.concat([v.sample(min(len(v), 40), random_state=SEED+6) for _,v in df.groupby("keep")]).sample(frac=1, random_state=SEED+6)
    keys = ["review_id", "sentence_id"]
    blind[keys+["text"]].to_json(OUT / "audit_filter_blind.jsonl", lines=True, orient="records")
    blind[keys+["keep","filter_reason"]].to_csv(OUT / "audit_filter_key.csv",index=False)
    retained = df[df.keep].copy()
    print(f"Segmented {len(df):,} sentences; kept {len(retained):,}; mask spans {dict(ner_counts)}", flush=True)
    model = Sentiment()
    texts = retained.text.tolist()
    probs = np.concatenate([model.scores(texts[s:s+3072]) for s in range(0,len(texts),3072)])
    retained["sentence_score"] = probs
    retained["sentence_sign"] = np.select([probs>=.65,probs<=.35], ["positive","negative"], default="uncertain")
    retained.merge(selected.drop(columns=["text"]), on=["item_id","review_id"], validate="many_to_one").to_json(OUT / "retained.jsonl.gz", lines=True, orient="records")
    counted = df.groupby("review_id").agg(n_sentences=("keep", "size"), n_retained=("keep","sum"))
    selected.drop(columns="text").join(counted, on="review_id").to_csv(OUT / "reviews.csv.gz", index=False)
    (OUT / "mask_counts.json").write_text(json.dumps(ner_counts, indent=2))


if __name__ == "__main__":
    generate()
