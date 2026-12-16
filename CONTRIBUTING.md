# Contributing

Thanks for looking at this. A few notes that keep changes easy to review:

- Run the tests before opening a pull request: `python -m pytest -q`.
- If you change normalization, tokenization, or ranking, run
  `python -m arabic_rag_eval.evaluate` and mention the before/after
  Recall@5, MRR, and citation coverage in the pull request.
- New sample documents or evaluation questions should be original text,
  and each question needs the document ids that should answer it.
- Keep the core library dependency-free. FastAPI is only for the API layer.
- Small, focused pull requests are easier to merge than large ones.
