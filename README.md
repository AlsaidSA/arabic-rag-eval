# Arabic RAG Eval

**Live demo:** https://alsaidsa.github.io/arabic-rag-eval/

I work on AI and machine learning projects in Riyadh, and a lot of the text I
deal with is Arabic. When I build a retrieval system over Arabic documents,
the first problems are usually not about the model. They are about spelling:
a query typed without diacritics does not match a document that has them,
the same word appears with three different forms of alef, and a number is
written with Arabic-Indic digits in one place and ASCII digits in another.

I built this project to have a small, measurable baseline for that work. It
normalizes Arabic text, indexes a sample corpus with BM25, answers questions
with extracts from the retrieved documents and a citation for each extract,
and scores itself against a labelled set of questions. When I change
something, I can see whether retrieval got better or worse instead of
guessing from two or three queries I tried by hand.

## What it does

- **Arabic normalization** (`arabic_rag_eval/normalize.py`): removes
  diacritics and tatweel, maps alef variants (أ إ آ ٱ) to ا, maps ى to ي,
  maps ة to ه (this one is optional — pass `teh_marbuta_to_heh=False` to
  keep ة, since the mapping can merge a few distinct words), and converts
  Arabic-Indic and Eastern Arabic-Indic digits to ASCII digits. English
  text is lowercased, so the same index handles both languages.
- **Tokenization and chunking**: tokens are Arabic or Latin words and
  numbers, with punctuation as a separator. `chunk_text` splits long
  documents into overlapping chunks sized in words or characters.
- **BM25 retrieval** over a sample corpus of 12 short documents I wrote for
  this project — half Arabic, half English, on topics like Riyadh, machine
  learning, RAG, and cloud basics. Title terms count twice.
- **Extractive answers with citations**: the answer is built from the
  sentences in the retrieved documents that mention the query terms, each
  followed by its `[doc_id]` citation.
- **An evaluation harness**: 12 labelled questions (Arabic and English),
  each with the document ids that should answer it, scored with Recall@k,
  MRR, and citation coverage.
- **A FastAPI service** and a **static browser demo** (`docs/index.html`)
  that runs the same normalization and BM25 scoring in plain JavaScript,
  with no external libraries.

## What it does not do

- It does not call a language model. Answers are extracts, word for word
  from the documents. That is a deliberate choice for now: every sentence
  can be checked against its citation. A generative step that takes the
  same retrieved passages and keeps the citations is on the roadmap below,
  as an option you plug your own model into.
- It does not do semantic search. BM25 matches words, not meaning, so a
  question that shares no vocabulary with the right document will miss it.
  The point of this project is to have the keyword baseline measured
  before adding embeddings, not to replace them.
- It does not stem Arabic words or handle dialects. Normalization fixes
  spelling variants; morphology is a bigger problem, and I want the
  evaluation set to show me where search actually fails before I add that.
- The sample corpus is 12 short documents. It is enough to test the code
  and catch regressions, not enough to claim anything about search quality
  on a real collection.

## Quickstart

You need Python 3.11 or newer.

```bash
git clone https://github.com/AlsaidSA/arabic-rag-eval.git
cd arabic-rag-eval
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Run the tests and the evaluation:

```bash
python -m pytest -q
python -m arabic_rag_eval.evaluate --k 5
python -m arabic_rag_eval.evaluate --k 5 --output results.json
```

Start the API:

```bash
uvicorn arabic_rag_eval.api:app --reload
```

Then open http://127.0.0.1:8000/docs for the interactive API page, or use
the examples below.

### Docker

```bash
docker build -t arabic-rag-eval .
docker run --rm -p 8000:8000 arabic-rag-eval
curl http://127.0.0.1:8000/health
```

### Browser demo

Open `docs/index.html` in a browser, or serve the folder:

```bash
python -m http.server --directory docs 8080
```

The demo embeds the same 12 documents and runs the same scoring in
JavaScript, so the ranking and scores match the Python package.

## API examples

Health check:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","documents":12}
```

Search (Arabic or English):

```bash
curl "http://127.0.0.1:8000/search?q=التشكيل%20والتطويل&k=3"
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "BM25 term frequency", "k": 3}'
```

Ask a question and get an extractive, cited answer:

```bash
curl "http://127.0.0.1:8000/ask?q=كيف%20أتعامل%20مع%20القيم%20المفقودة%20في%20البيانات؟"
```

The response contains the answer text with `[doc_id]` citations, the list
of cited document ids, and the source documents with their BM25 scores.

Run the evaluation over HTTP:

```bash
curl "http://127.0.0.1:8000/evaluate?k=5"
```

## Evaluation results

These are the numbers from running the harness on the bundled data
(12 documents, 12 labelled questions) with the code in this repository:

| Metric | Value |
| --- | ---: |
| Recall@5 | 1.0000 |
| Recall@3 | 1.0000 |
| MRR | 1.0000 |
| Citation coverage | 1.0000 |

Every question retrieved its expected document first, and every answer
cited it. I am not going to pretend that means much on its own: I wrote
both the documents and the questions, the corpus is tiny, and each question
shares clear vocabulary with its document. The value of the harness is
that it is a fixed yardstick — when I add stemming, embeddings, or a
larger and messier corpus, these numbers will move, and I will be able to
see by how much. Citation coverage here means the fraction of questions
whose extractive answer cites at least one expected document.

## Architecture

```
arabic_rag_eval/
  normalize.py   Arabic normalization rules
  tokenize.py    tokenization on top of normalization
  chunking.py    overlapping chunks, sized in words or characters
  bm25.py        in-memory BM25 index (k1=1.5, b=0.75)
  answer.py      extractive answers with [doc_id] citations
  metrics.py     Recall@k, MRR, citation coverage
  data.py        loaders for the bundled JSONL files
  evaluate.py    evaluation harness and CLI
  api.py         FastAPI app: /health /search /ask /evaluate
  data/
    corpus.jsonl         12 sample documents (Arabic + English)
    eval_questions.jsonl 12 labelled questions with expected doc ids
docs/index.html  static demo, same scoring in vanilla JavaScript
tests/           pytest suite for normalization, chunking, BM25,
                 metrics, and the API
```

The core library uses only the Python standard library. FastAPI, Uvicorn,
and Pydantic are only needed for the API layer. The index is built in
memory at startup, which is fine at this size and keeps the code simple
enough to read in one sitting.

A query flows through the system like this: normalize and tokenize the
query the same way documents were processed, score every document with
BM25, take the top results, and for `/ask`, pick the sentence in each
result that mentions the most query terms and attach its citation.

## Roadmap

- A larger, less tidy evaluation set: questions that paraphrase instead of
  sharing vocabulary, dialect wording, and documents long enough to need
  chunking before indexing.
- Arabic light stemming behind a flag, measured against the harness before
  it becomes the default.
- An embedding retriever next to BM25, with the same labelled set scoring
  both, and a simple hybrid that merges the two rankings.
- A pluggable generation step: pass the retrieved passages to a model of
  your choice, keep the `[doc_id]` citations, and check that every claim
  in the generated answer points at a retrieved document.
- Loading your own corpus from a folder of text or JSONL files instead of
  only the bundled sample.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The short version: run the tests,
and if you change ranking or normalization, include the evaluation numbers
before and after.

## License

MIT. See [LICENSE](LICENSE).
