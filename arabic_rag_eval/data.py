"""Load the bundled sample corpus and labelled evaluation questions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .bm25 import Document

_DATA_DIR = Path(__file__).parent / "data"
CORPUS_PATH = _DATA_DIR / "corpus.jsonl"
EVAL_PATH = _DATA_DIR / "eval_questions.jsonl"


@dataclass
class EvalQuestion:
    id: str
    question: str
    lang: str
    expected_doc_ids: list[str]


def load_corpus(path: Path | str = CORPUS_PATH) -> list[Document]:
    documents = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            documents.append(
                Document(
                    id=row["id"],
                    title=row["title"],
                    text=row["text"],
                    lang=row.get("lang", "en"),
                )
            )
    return documents


def load_eval_questions(path: Path | str = EVAL_PATH) -> list[EvalQuestion]:
    questions = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            questions.append(
                EvalQuestion(
                    id=row["id"],
                    question=row["question"],
                    lang=row.get("lang", "en"),
                    expected_doc_ids=list(row["expected_doc_ids"]),
                )
            )
    return questions
