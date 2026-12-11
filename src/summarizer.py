"""Extractive summarisation: keep the highest-scoring sentences, in original order."""
from text_utils import split_sentences, tokenize


def summarize(text, idf, ratio=0.3):
    """Score each sentence by the average TF-IDF weight of its words (IDF from the
    whole corpus, so topic-specific words count most) and keep the top `ratio`."""
    sents = split_sentences(text)
    if len(sents) <= 2:
        return text, 1.0
    scores = []
    for s in sents:
        toks = tokenize(s)
        scores.append(sum(idf.get(t, 0.0) for t in toks) / len(toks) if toks else 0.0)
    k = max(1, round(len(sents) * ratio))
    keep = sorted(sorted(range(len(sents)), key=lambda i: scores[i], reverse=True)[:k])
    summary = ' '.join(sents[i] for i in keep)
    return summary, len(summary.split()) / len(text.split())


def key_terms(text, idf, n=5):
    """Words that are frequent in this document but rare across the corpus."""
    counts = {}
    for t in tokenize(text):
        counts[t] = counts.get(t, 0) + 1
    scored = {t: c * idf.get(t, 0.0) for t, c in counts.items()}
    return sorted(scored, key=scored.get, reverse=True)[:n]
