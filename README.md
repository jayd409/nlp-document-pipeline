# NLP Document Pipeline

Reading a pile of policy documents takes hours. This pipeline summarises each one, pulls out the key terms and answers plain-English questions about the content, all in pure Python.

**Live case study:** https://jayd409.github.io/projects/nlp-document-pipeline/

## Business question
Can short policy and industry briefs be summarised, tagged and searched automatically without large models?

## Approach
- Extractive summarisation: scores sentences by average TF-IDF weight (IDF from the whole corpus) and keeps the top 30%.
- Key-term extraction: words frequent in a document but rare across the corpus.
- Question answering: retrieves the most similar sentences to a question using TF-IDF vectors and cosine similarity.
- Evaluation: 20 hand-written, paraphrased questions, each labelled with the document that should answer it.

## Key results
- 10 documents summarised to 29% of their original length on average.
- The top answer comes from the correct document for 95% of evaluation questions, and the correct document is in the top 3 answers for 100%.
- This measures retrieval of the right document; it does not judge whether each sentence fully answers the question.

## Data
Ten short briefs written for this project (included in src/data.py). Everything is pure Python; no external models.

## How to run
Requires Python 3.9 or newer.

```bash
git clone https://github.com/jayd409/nlp-document-pipeline.git
cd nlp-document-pipeline
pip install -r requirements.txt
python main.py
```

Then open `outputs/nlp_dashboard.html` in a browser.

## Outputs
- `outputs/nlp_dashboard.html`
- `outputs/document_summaries.csv`
- `outputs/qa_evaluation.csv`

## Project structure
```
.gitignore
main.py
requirements.txt
src/data.py
src/evaluation.py
src/qa_engine.py
src/summarizer.py
src/text_utils.py
src/utils.py
```

## Tech stack
Python, pandas, Matplotlib

## Author
Jay Desai · [desai.p.jay@gmail.com](mailto:desai.p.jay@gmail.com) · [Portfolio](https://jayd409.github.io) · [GitHub](https://github.com/jayd409)
