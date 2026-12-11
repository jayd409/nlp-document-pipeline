"""NLP Document Pipeline: extractive summarisation, key-term extraction and
retrieval-based question answering over ten policy/industry briefs, in pure Python."""
import os
import sys
import time

sys.path.insert(0, 'src')
os.makedirs('outputs', exist_ok=True)

import matplotlib.pyplot as plt
import pandas as pd

from data import load_docs
from evaluation import EVAL_SET, evaluate
from qa_engine import SentenceIndex
from summarizer import key_terms, summarize
from text_utils import idf_weights
from utils import save_html

docs = load_docs()
idf = idf_weights([d['text'] for d in docs])
print(f"NLP Document Pipeline — {len(docs)} documents, "
      f"{sum(len(d['text'].split()) for d in docs):,} words")

# 1. Summarisation + key terms for every document
print("\n=== SUMMARIES (top 30% of sentences by TF-IDF) ===")
summ_rows = []
for d in docs:
    summary, ratio = summarize(d['text'], idf, ratio=0.3)
    terms = key_terms(d['text'], idf, n=5)
    summ_rows.append({'title': d['title'], 'words': len(d['text'].split()),
                      'summary_words': len(summary.split()), 'kept_pct': round(ratio * 100, 1),
                      'key_terms': ', '.join(terms), 'summary': summary})
    print(f"\n{d['title']}  ({len(d['text'].split())} → {len(summary.split())} words)")
    print(f"  Key terms: {', '.join(terms)}")
    print(f"  Summary : {summary[:220]}{'...' if len(summary) > 220 else ''}")
summ = pd.DataFrame(summ_rows)
summ.drop(columns='summary').to_csv('outputs/document_summaries.csv', index=False)

# 2. Question answering
index = SentenceIndex(docs)
print(f"\n=== QUESTION ANSWERING ({len(index.rows)} indexed sentences) ===")
demo_qs = ["How is machine learning changing healthcare?",
           "What renewable energy sources are most promising?",
           "What cybersecurity threats are most critical?"]
for q in demo_qs:
    t0 = time.perf_counter()
    hits = index.answer(q, k=2)
    ms = (time.perf_counter() - t0) * 1000
    print(f"\nQ: {q}  ({ms:.1f} ms)")
    for doc_id, title, sent, score in hits:
        print(f"  [{score:.2f}] ({title}) {sent[:150]}{'...' if len(sent) > 150 else ''}")

# 3. Evaluation on a labelled question set
top1, top3, eval_rows = evaluate(index)
ev = pd.DataFrame(eval_rows)
ev.to_csv('outputs/qa_evaluation.csv', index=False)
print(f"\n=== EVALUATION ({len(EVAL_SET)} labelled questions) ===")
print(f"  Top-1 accuracy (best answer from the right document): {top1:.0%}")
print(f"  Top-3 accuracy (right document among top 3 answers) : {top3:.0%}")
missed = ev[~ev['top1_correct']]
if len(missed):
    print("  Missed at top-1:")
    for _, r in missed.iterrows():
        print(f"   - {r['question']}  (expected {r['expected']}, got {r['top_answer_doc']})")

# Dashboard
charts = []
fig, ax = plt.subplots(figsize=(9, 5))
s = summ.sort_values('words')
ax.barh(s['title'], s['words'], color='#CBD5E1', label='Original')
ax.barh(s['title'], s['summary_words'], color='#2563EB', label='Summary')
ax.set_xlabel('Words'); ax.legend(); ax.set_title('Original vs Summary Length')
charts.append(('Summary Length by Document', fig))

fig, ax = plt.subplots(figsize=(9, 5))
ax.axis('off')
tbl = ax.table(cellText=summ[['title', 'key_terms']].values, colLabels=['Document', 'Key terms (TF-IDF)'],
               cellLoc='left', colLoc='left', loc='center', colWidths=[0.38, 0.62])
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.5)
ax.set_title('Key Terms Extracted per Document')
charts.append(('Key Terms', fig))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(['Top-1', 'Top-3'], [top1 * 100, top3 * 100], color=['#2563EB', '#60A5FA'])
for i, v in enumerate([top1, top3]):
    ax.text(i, v * 100 + 2, f'{v:.0%}', ha='center', fontweight='bold')
ax.set_ylim(0, 110); ax.set_ylabel('% of questions')
ax.set_title(f'Q&A Retrieval Accuracy ({len(EVAL_SET)} labelled questions)')
charts.append(('Q&A Accuracy', fig))

fig, ax = plt.subplots(figsize=(10, 5))
ax.axis('off')
rows = []
for q in demo_qs:
    h = index.answer(q, k=1)[0]
    rows.append([q, h[1], (h[2][:70] + '...') if len(h[2]) > 70 else h[2]])
tbl = ax.table(cellText=rows, colLabels=['Question', 'Source document', 'Best answer'],
               cellLoc='left', colLoc='left', loc='center', colWidths=[0.3, 0.22, 0.48])
tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1, 2.2)
ax.set_title('Sample Answers')
charts.append(('Sample Answers', fig))

kpis = [
    ('Documents', f"{len(docs)}"),
    ('Avg Summary Length', f"{summ['kept_pct'].mean():.0f}% of original"),
    ('Right Source Doc (top answer)', f"{top1:.0%}"),
    ('Right Source Doc (top 3)', f"{top3:.0%}"),
]
save_html(charts, 'NLP Document Pipeline', kpis=kpis, path='outputs/nlp_dashboard.html')
print("\n✓ Outputs: outputs/nlp_dashboard.html, document_summaries.csv, qa_evaluation.csv")
