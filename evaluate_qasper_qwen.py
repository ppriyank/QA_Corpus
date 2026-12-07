#!/usr/bin/env python3
"""Run Qwen passage reranking and question answering over QASPER train."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from sklearn.feature_extraction.text import TfidfVectorizer


DEFAULT_DATASET = Path("/data/priyank/synthetic/Qasper/qasper-train-v0.3.json")
DEFAULT_MODEL = "Qwen/Qwen3.6-7B"
DEFAULT_RERANKER = "Qwen/Qwen3-VL-Reranker-8B"
RERANK_INSTRUCTION = (
    "Given a search query, retrieve relevant text passages that answer the query."
)


@dataclass(frozen=True)
class Passage:
    paper_id: str
    source_type: str
    section: str
    text: str
    evidence_text: str
    section_index: Optional[int] = None
    paragraph_index: Optional[int] = None
    item_index: Optional[int] = None
    file: str = ""


def build_passages(papers: dict[str, dict[str, Any]]) -> list[Passage]:
    passages: list[Passage] = []
    for paper_id, paper in papers.items():
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
        if title:
            passages.append(
                Passage(paper_id, "title", "Title", title, title)
            )
        if abstract:
            passages.append(
                Passage(paper_id, "abstract", "Abstract", abstract, abstract)
            )

        for section_index, section in enumerate(paper.get("full_text", []), start=1):
            section_name = section.get("section_name") or "Unlabeled section"
            for paragraph_index, paragraph in enumerate(
                section.get("paragraphs", []), start=1
            ):
                if paragraph and paragraph.strip():
                    passages.append(
                        Passage(
                            paper_id,
                            "paragraph",
                            section_name,
                            paragraph,
                            paragraph,
                            section_index,
                            paragraph_index,
                        )
                    )

        for item_index, figure_or_table in enumerate(
            paper.get("figures_and_tables", []), start=1
        ):
            caption = figure_or_table.get("caption", "")
            if caption:
                evidence = f"FLOAT SELECTED: {caption}"
                passages.append(
                    Passage(
                        paper_id,
                        "figure/table",
                        "Figure/table",
                        evidence,
                        evidence,
                        item_index=item_index,
                        file=figure_or_table.get("file", ""),
                    )
                )

    if not passages:
        raise ValueError("No searchable text passages were found in the dataset.")
    return passages


class CorpusRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=250_000,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(p.text for p in passages)

    def retrieve(self, question: str, top_k: int) -> list[tuple[int, Passage]]:
        query_vector = self.vectorizer.transform([question])
        if query_vector.nnz == 0:
            return []
        scores = (self.matrix @ query_vector.T).toarray().ravel()
        ranked = scores.argsort()[::-1]
        return [
            (int(index), self.passages[int(index)])
            for index in ranked[:top_k]
            if scores[index] > 0
        ]


def passage_reference(index: int, passage: Passage) -> dict[str, Any]:
    return {
        "passage_id": f"P{index}",
        "paper_id": passage.paper_id,
        "source_type": passage.source_type,
        "section": passage.section,
        "section_index": passage.section_index,
        "paragraph_index": passage.paragraph_index,
        "item_index": passage.item_index,
        "file": passage.file,
    }


class QwenVLReranker:
    def __init__(self, model_id: str) -> None:
        try:
            from transformers import AutoProcessor
        except ImportError as error:
            raise RuntimeError(
                "Qwen3-VL reranking requires a recent Transformers release "
                "(>=4.57.0)."
            ) from error
        try:
            from transformers import AutoModelForMultimodalLM
        except ImportError:
            try:
                from transformers import (
                    Qwen3VLForConditionalGeneration as AutoModelForMultimodalLM,
                )
            except ImportError as error:
                raise RuntimeError(
                    "This Transformers release does not provide a Qwen3-VL "
                    "multimodal language model class."
                ) from error

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id, device_map="auto"
        )
        model.eval()
        self.model = model

        vocabulary = self.processor.tokenizer.get_vocab()
        try:
            yes_id, no_id = vocabulary["yes"], vocabulary["no"]
        except KeyError as error:
            raise ValueError(
                "The reranker tokenizer must contain the 'yes' and 'no' score tokens."
            ) from error
        output_weights = model.get_output_embeddings().weight
        self.score_delta = (
            output_weights[yes_id] - output_weights[no_id]
        ).detach()

    def score(
        self,
        question: str,
        passages: list[tuple[int, Passage]],
        max_passage_chars: int,
        batch_size: int,
    ) -> list[float]:
        scores: list[float] = []
        system_message = (
            'Judge whether the Document meets the requirements based on the Query '
            'and the Instruct provided. Note that the answer can only be "yes" or "no".'
        )
        for offset in range(0, len(passages), batch_size):
            batch = passages[offset : offset + batch_size]
            prompts = []
            for _, passage in batch:
                document = passage.text[:max_passage_chars]
                messages = [
                    {"role": "system", "content": system_message},
                    {
                        "role": "user",
                        "content": (
                            f"<Instruct>: {RERANK_INSTRUCTION}\n"
                            f"<Query>: {question}\n"
                            f"<Document>: {document}"
                        ),
                    },
                ]
                prompts.append(
                    self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )

            inputs = self.processor(
                text=prompts,
                padding=True,
                truncation=True,
                max_length=8192,
                return_tensors="pt",
            )
            input_device = self.model.get_input_embeddings().weight.device
            inputs = inputs.to(input_device)
            with torch.inference_mode():
                hidden = self.model.model(**inputs).last_hidden_state[:, -1, :]
                hidden = hidden.to(self.score_delta.device)
                batch_scores = torch.sigmoid(hidden @ self.score_delta)
            scores.extend(batch_scores.float().cpu().tolist())
        return scores


def rerank_passages(
    question: str,
    candidates: list[tuple[int, Passage]],
    reranker: QwenVLReranker,
    top_k: int,
    max_passage_chars: int,
    batch_size: int,
) -> list[tuple[int, Passage]]:
    scores = reranker.score(question, candidates, max_passage_chars, batch_size)
    ranked = sorted(
        zip(candidates, scores), key=lambda item: item[1], reverse=True
    )
    return [candidate for candidate, _ in ranked[:top_k]]


def make_prompt(
    question: str,
    retrieved: list[tuple[int, Passage]],
    max_passage_chars: int,
) -> str:
    context: list[str] = []
    for index, passage in retrieved:
        text = passage.text
        if len(text) > max_passage_chars:
            text = text[:max_passage_chars].rsplit(" ", 1)[0] + "..."
        context.append(
            f"[P{index}] Paper {passage.paper_id} | {passage.section}\n{text}"
        )
    passages = "\n\n".join(context) if context else "(No passages retrieved.)"
    return (
        "Answer the question using only the supplied passages. The passages were "
        "retrieved from the full QASPER training-paper corpus. If they do not "
        "support an answer, answer exactly \"Unanswerable\". For a yes/no question, "
        "answer exactly \"Yes\" or \"No\" when supported. Select evidence passage "
        "IDs that directly support the answer. Also provide short, exact sentences "
        "copied from those passages as highlighted evidence. Do not invent passages "
        "or explain your reasoning.\n\n"
        "Return only a JSON object with this schema:\n"
        '{"answer": "string", "evidence_ids": ["P123"], '
        '"highlighted_evidence": ["exact sentence"]}\n\n'
        f"Question:\n{question}\n\nRetrieved passages:\n{passages}"
    )


def parse_response(
    response: str,
    retrieved: list[tuple[int, Passage]],
    question_id: str,
) -> tuple[str, list[str], list[str], list[dict[str, Any]], list[str]]:
    """Parse the model's JSON. Never raises: problems are returned as errors so a
    malformed response is recorded (with an empty prediction) instead of
    aborting the whole run."""
    errors: list[str] = []
    response = re.sub(r"<think>.*?(</think>|$)", "", response, flags=re.DOTALL)
    start = response.find("{")
    end = response.rfind("}")
    result: dict[str, Any] = {}
    if start < 0 or end < start:
        errors.append("no JSON object in response")
    else:
        try:
            parsed = json.loads(response[start : end + 1])
            if isinstance(parsed, dict):
                result = parsed
            else:
                errors.append("JSON is not an object")
        except json.JSONDecodeError as error:
            errors.append(f"invalid JSON: {error}")

    answer = result.get("answer")
    evidence_ids = result.get("evidence_ids")
    highlighted = result.get("highlighted_evidence")
    if result and (not isinstance(answer, str) or not answer.strip()):
        errors.append("empty or invalid answer")
    if not isinstance(answer, str):
        answer = ""
    if not isinstance(evidence_ids, list):
        if result:
            errors.append("invalid evidence_ids")
        evidence_ids = []
    evidence_ids = [item.strip() for item in evidence_ids if isinstance(item, str)]
    if not isinstance(highlighted, list):
        if result:
            errors.append("invalid highlighted_evidence")
        highlighted = []

    passage_by_id = {f"P{index}": (index, passage) for index, passage in retrieved}
    unknown_ids = [item for item in evidence_ids if item not in passage_by_id]
    if unknown_ids:
        errors.append(f"evidence_ids not in context (dropped): {unknown_ids}")
    known_ids = list(dict.fromkeys(i for i in evidence_ids if i in passage_by_id))
    evidence = list(
        dict.fromkeys(passage_by_id[item][1].evidence_text for item in known_ids)
    )
    evidence_refs = [passage_reference(*passage_by_id[item]) for item in known_ids]
    highlighted = list(
        dict.fromkeys(
            item.strip() for item in highlighted if isinstance(item, str) and item.strip()
        )
    )
    return answer.strip(), evidence, highlighted, evidence_refs, errors


def load_model(model_id: str) -> tuple[Any, Any, torch.device]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if torch.cuda.is_available():
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    input_device = model.get_input_embeddings().weight.device
    return tokenizer, model, input_device


def generate(
    tokenizer: Any,
    model: Any,
    input_device: torch.device,
    prompt: str,
    max_new_tokens: int,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    # enable_thinking=False: Qwen3-family templates otherwise emit a <think>
    # block that can exhaust max_new_tokens before the JSON answer.
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = tokenizer(formatted, return_tensors="pt").to(input_device)
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, encoded["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def answer_references(annotation: dict[str, Any]) -> tuple[str, str]:
    answer = annotation["answer"]
    if answer["unanswerable"]:
        return "Unanswerable", "none"
    if answer["extractive_spans"]:
        return ", ".join(answer["extractive_spans"]), "extractive"
    if answer["free_form_answer"]:
        return answer["free_form_answer"], "abstractive"
    if answer["yes_no"] is True:
        return "Yes", "boolean"
    if answer["yes_no"] is not None:
        return "No", "boolean"
    raise ValueError(
        f"Answer annotation {annotation.get('annotation_id')} has no answer type."
    )


def normalize_answer(text: str) -> str:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    common = Counter(predicted_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def set_f1(prediction: list[str], reference: list[str]) -> float:
    predicted_set, reference_set = set(prediction), set(reference)
    if not predicted_set and not reference_set:
        return 1.0
    overlap = len(predicted_set & reference_set)
    if not overlap:
        return 0.0
    precision = overlap / len(predicted_set)
    recall = overlap / len(reference_set)
    return 2 * precision * recall / (precision + recall)


def evaluate(
    questions: list[tuple[str, dict[str, Any], dict[str, Any]]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    answer_scores: list[float] = []
    evidence_scores: list[float] = []
    highlighted_scores: list[float] = []
    answer_scores_by_type: dict[str, list[float]] = {
        "extractive": [],
        "abstractive": [],
        "boolean": [],
        "none": [],
    }
    missing = 0

    for _, _, question in questions:
        question_id = question["question_id"]
        prediction = predictions.get(question_id)
        if prediction is None:
            missing += 1
            answer_scores.append(0.0)
            evidence_scores.append(0.0)
            highlighted_scores.append(0.0)
            continue

        references = [answer_references(a) for a in question["answers"]]
        scored_answers = [
            (token_f1(prediction["predicted_answer"], text), answer_type)
            for text, answer_type in references
        ]
        best_answer_score, best_answer_type = max(scored_answers, key=lambda item: item[0])
        answer_scores.append(best_answer_score)
        answer_scores_by_type[best_answer_type].append(best_answer_score)

        evidence_scores.append(
            max(
                set_f1(prediction["predicted_evidence"], a["answer"]["evidence"])
                for a in question["answers"]
            )
        )
        highlighted_scores.append(
            max(
                set_f1(
                    prediction["predicted_highlighted_evidence"],
                    a["answer"]["highlighted_evidence"],
                )
                for a in question["answers"]
            )
        )

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "questions": len(questions),
        "predictions": len(predictions),
        "missing_predictions": missing,
        "answer_f1": mean(answer_scores),
        "answer_f1_by_type": {
            answer_type: mean(values)
            for answer_type, values in answer_scores_by_type.items()
        },
        "evidence_f1": mean(evidence_scores),
        "highlighted_evidence_f1": mean(highlighted_scores),
    }


def load_existing_predictions(path: Path, model_id: str) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return predictions
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            result = json.loads(line)
            if result.get("model_id") != model_id:
                raise ValueError(
                    f"{path}:{line_number} was produced by a different model; "
                    "use --overwrite or a different output path."
                )
            question_id = result["question_id"]
            if question_id in predictions:
                raise ValueError(f"Duplicate prediction for question {question_id}.")
            predictions[question_id] = result
    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--reranker-model-id", default=DEFAULT_RERANKER)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "/data/priyank/synthetic/Qasper/qwen3-vl-reranker-train-predictions.jsonl"
        ),
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=32,
        help="Number of TF-IDF candidates to rerank for each question.",
    )
    parser.add_argument("--rerank-batch-size", type=int, default=4)
    parser.add_argument("--max-passage-chars", type=int, default=2000)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, help="Run only the first N questions.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing prediction file instead of resuming it.",
    )
    args = parser.parse_args()
    if (
        args.top_k < 1
        or args.candidate_k < 1
        or args.rerank_batch_size < 1
        or args.max_passage_chars < 1
        or args.max_new_tokens < 1
    ):
        parser.error(
            "--top-k, --candidate-k, --rerank-batch-size, "
            "--max-passage-chars, and --max-new-tokens must be positive."
        )
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    return args


def main() -> None:
    args = parse_args()
    with args.dataset.open(encoding="utf-8") as file:
        papers = json.load(file)
    if not isinstance(papers, dict):
        raise ValueError(f"Expected a paper-id keyed JSON object in {args.dataset}.")

    questions = [
        (paper_id, paper, question)
        for paper_id, paper in papers.items()
        for question in paper["qas"]
    ]
    if args.limit is not None:
        questions = questions[: args.limit]

    passages = build_passages(papers)
    print(f"Indexing {len(passages):,} passages from {len(papers):,} papers...")
    retriever = CorpusRetriever(passages)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = (
        {}
        if args.overwrite
        else load_existing_predictions(args.output, args.model_id)
    )
    if predictions and any(
        prediction.get("reranker_model_id") != args.reranker_model_id
        for prediction in predictions.values()
    ):
        raise ValueError(
            f"{args.output} was generated with a different reranker; "
            "use --overwrite or a different output path."
        )
    reranker = QwenVLReranker(args.reranker_model_id)
    tokenizer, model, input_device = load_model(args.model_id)
    mode = "w" if args.overwrite else "a"
    with args.output.open(mode, encoding="utf-8") as output_file:
        for index, (paper_id, _, question) in enumerate(questions, start=1):
            question_id = question["question_id"]
            if question_id in predictions:
                continue
            candidates = retriever.retrieve(question["question"], args.candidate_k)
            retrieved = rerank_passages(
                question["question"],
                candidates,
                reranker,
                args.top_k,
                args.max_passage_chars,
                args.rerank_batch_size,
            )
            prompt = make_prompt(
                question["question"], retrieved, args.max_passage_chars
            )
            response = generate(
                tokenizer, model, input_device, prompt, args.max_new_tokens
            )
            answer, evidence, highlighted, evidence_refs, errors = parse_response(
                response, retrieved, question_id
            )
            if errors:
                print(f"[warn] {question_id}: {'; '.join(errors)}")
            prediction = {
                "question_id": question_id,
                "question": question["question"],
                "predicted_answer": answer,
                "predicted_evidence": evidence,
                "predicted_highlighted_evidence": highlighted,
                "predicted_evidence_passages": evidence_refs,
                "raw_response": response,
                "parse_errors": errors,
                "candidate_passages": [
                    passage_reference(passage_index, passage)
                    for passage_index, passage in candidates
                ],
                "retrieved_passages": [
                    passage_reference(passage_index, passage)
                    for passage_index, passage in retrieved
                ],
                "retrieved_paper_ids": list(
                    dict.fromkeys(passage.paper_id for _, passage in retrieved)
                ),
                "model_id": args.model_id,
                "reranker_model_id": args.reranker_model_id,
            }
            output_file.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            output_file.flush()
            predictions[question_id] = prediction
            if index % 10 == 0 or index == len(questions):
                print(f"Processed {index}/{len(questions)} questions.")

    question_ids = {question["question_id"] for _, _, question in questions}
    run_predictions = {
        question_id: prediction
        for question_id, prediction in predictions.items()
        if question_id in question_ids
    }
    metrics = evaluate(questions, run_predictions)
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Predictions: {args.output}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
