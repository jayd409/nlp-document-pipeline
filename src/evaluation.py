"""Hand-written evaluation questions: each should be answered from one document.

Questions are paraphrased (they do not copy sentences from the documents), so a
correct answer requires matching meaning-bearing words, not exact text.
"""
EVAL_SET = [
    ("What is the main human cause of global warming?", "doc_001"),
    ("How much have average temperatures risen since before industrialisation?", "doc_001"),
    ("Can algorithms detect cancer in medical scans as well as radiologists?", "doc_002"),
    ("How does machine learning speed up drug discovery?", "doc_002"),
    ("Why are semiconductor chips in short supply?", "doc_003"),
    ("How are companies making their supply chains more resilient?", "doc_003"),
    ("When did the Federal Reserve start raising interest rates?", "doc_004"),
    ("How do higher interest rates affect mortgages and borrowing?", "doc_004"),
    ("How much have battery costs fallen for electric cars?", "doc_005"),
    ("Why does charging infrastructure matter for EV adoption?", "doc_005"),
    ("Are people who work from home more productive?", "doc_006"),
    ("What tools help remote teams collaborate?", "doc_006"),
    ("How do ransomware gangs make money?", "doc_007"),
    ("What is a software supply chain attack?", "doc_007"),
    ("What can large language models do for businesses?", "doc_008"),
    ("Where is computer vision used?", "doc_008"),
    ("How much has the cost of solar panels dropped?", "doc_009"),
    ("Why is battery storage important for wind and solar power?", "doc_009"),
    ("How do qubits use superposition and entanglement?", "doc_010"),
    ("What limits today's quantum computers?", "doc_010"),
]


def evaluate(index):
    """Top-1 and top-3 accuracy: is a sentence from the right document returned?"""
    rows, top1, top3 = [], 0, 0
    for question, doc_id in EVAL_SET:
        hits = index.answer(question, k=3)
        ids = [h[0] for h in hits]
        t1, t3 = bool(ids) and ids[0] == doc_id, doc_id in ids
        top1 += t1
        top3 += t3
        rows.append({'question': question, 'expected': doc_id,
                     'top_answer_doc': ids[0] if ids else None, 'top1_correct': t1, 'top3_correct': t3})
    n = len(EVAL_SET)
    return top1 / n, top3 / n, rows
