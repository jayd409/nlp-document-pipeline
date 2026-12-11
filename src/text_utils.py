"""Tokenising, sentence splitting and TF-IDF weights shared by every task."""
import math
import re
from collections import Counter

STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
    'from', 'as', 'is', 'was', 'are', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'it', 'its', 'this',
    'that', 'these', 'those', 'i', 'you', 'he', 'she', 'we', 'they', 'their', 'what', 'which',
    'who', 'when', 'where', 'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more', 'most',
    'other', 'some', 'any', 'many', 'much', 'such', 'so', 'than', 'not', 'no', 'nor', 'only',
    'just', 'even', 'also', 'back', 'up', 'out', 'into', 'over', 'while', 'through', 'across',
    'including', 'like', 'within', 'between', 'about', 'whether', 'there', 'our', 'your',
}


def tokenize(text):
    """Lower-case word tokens with stopwords and very short words removed."""
    words = re.findall(r"[a-z]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def split_sentences(text):
    """Split on sentence-ending punctuation followed by whitespace."""
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]


def idf_weights(texts):
    """Smoothed inverse document frequency over a list of texts."""
    n = len(texts)
    df = Counter(tok for t in texts for tok in set(tokenize(t)))
    return {tok: math.log((1 + n) / (1 + c)) + 1 for tok, c in df.items()}


def tfidf_vector(text, idf):
    tf = Counter(tokenize(text))
    return {tok: cnt * idf.get(tok, 0.0) for tok, cnt in tf.items()}


def cosine(a, b):
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0
