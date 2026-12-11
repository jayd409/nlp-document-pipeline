"""Retrieval-based question answering over document sentences (TF-IDF + cosine)."""
from text_utils import cosine, idf_weights, split_sentences, tfidf_vector


class SentenceIndex:
    def __init__(self, docs):
        self.rows = [(d['id'], d['title'], s) for d in docs for s in split_sentences(d['text'])
                     if len(s.split()) >= 5]
        self.idf = idf_weights([r[2] for r in self.rows])
        self.vecs = [tfidf_vector(r[2], self.idf) for r in self.rows]

    def answer(self, question, k=3):
        """Return the k most similar sentences as (doc_id, title, sentence, score)."""
        q = tfidf_vector(question, self.idf)
        scored = [(cosine(q, v), i) for i, v in enumerate(self.vecs)]
        scored.sort(reverse=True)
        return [(*self.rows[i], round(s, 3)) for s, i in scored[:k] if s > 0]
