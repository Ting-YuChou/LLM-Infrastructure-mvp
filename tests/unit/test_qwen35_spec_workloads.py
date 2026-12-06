"""benchmarks/qwen35/make_spec_workloads.py with made-up datasets and a
whitespace tokenizer: the shared-prefix workloads (fewshot, docqa) next to the
others."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "qwen35" / "make_spec_workloads.py"
spec = importlib.util.spec_from_file_location("make_spec_workloads", SCRIPT)
workloads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workloads)


class _Tokenizer:
    """A token per whitespace-separated word; Qwen3.5's chat template, thinking off or on."""

    bos_token = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        tail = "" if enable_thinking else "<think>\n\n</think>\n\n"
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n{tail}"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=text.split())


def _words(count, tag):
    return " ".join(f"{tag}{i}" for i in range(count))


def test_a_worked_answer_loses_its_calculator_notes():
    answer = "She sold 48/2 = <<48/2=24>>24 clips in May.\nIn all 48+24 = <<48+24=72>>72.\n#### 72"
    assert workloads.worked(answer) == "She sold 48/2 = 24 clips in May.\nIn all 48+24 = 72.\nThe answer is 72."


def test_the_fewshot_prefix_takes_the_fewest_examples_past_its_tokens(monkeypatch):
    monkeypatch.setattr(workloads, "FEWSHOT_TOKENS", 60)
    examples = [(_words(10, f"q{i}_"), _words(10, f"a{i}_") + "\n#### 3") for i in range(10)]
    text, count, tokens = workloads.fewshot_prefix(_Tokenizer(), examples)
    # 16 words of instructions, then 26 words an example ("Question:", 10, "Answer:", 10,
    # "The answer is 3."): one example has 42, two 68.
    assert (count, tokens) == (2, 16 + 2 * 26)
    assert text.endswith("Answer: " + _words(10, "a1_") + "\nThe answer is 3.")
    with pytest.raises(ValueError):
        workloads.fewshot_prefix(_Tokenizer(), examples[:1])


def test_docqa_asks_every_document_its_first_question_first():
    prompts = workloads.docqa(["A", "B", "C"], 6)
    first, second = workloads.DOCQA_QUESTIONS[:2]
    assert prompts == [f"{a}\n\n{q}" for q in (first, second) for a in "ABC"]
    with pytest.raises(ValueError):
        workloads.docqa(["A", "B", "C"], 7)
    with pytest.raises(ValueError):
        workloads.docqa(["A"], len(workloads.DOCQA_QUESTIONS) + 1)


def test_documents_join_short_articles_until_their_tokens(monkeypatch):
    """Articles of "long"'s lengths (1,000 tokens and up) are left out; the
    others join in order until a document has DOCQA_TOKENS tokens."""
    monkeypatch.setattr(workloads, "DOCQA_TOKENS", 60)
    rows = [{"article": _words(n, f"a{i}_")} for i, n in enumerate((5, 50, 20, 1200, 30, 40, 60))]
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: rows))
    first, second = workloads.documents(_Tokenizer(), 2)
    assert first == "\n\n".join(f"Article {j + 1}:\n{rows[i]['article']}" for j, i in enumerate((0, 1, 2)))
    assert second == f"Article 1:\n{rows[4]['article']}\n\nArticle 2:\n{rows[5]['article']}"
    assert len(workloads.documents(_Tokenizer(), 3)) == 3
    with pytest.raises(ValueError):
        workloads.documents(_Tokenizer(), 4)


def test_main_writes_the_shared_prefix_files(tmp_path, monkeypatch):
    monkeypatch.setattr(workloads, "alpaca", lambda: [f"alpaca {i}" for i in range(1000)])
    monkeypatch.setattr(workloads, "humaneval", lambda: [f"he {i}" for i in range(164)])
    monkeypatch.setattr(workloads, "gsm8k", lambda: [f"test question {i}" for i in range(1319)])
    monkeypatch.setattr(workloads, "long_articles", lambda tok, n: [f"article {i}" for i in range(n)])
    monkeypatch.setattr(workloads, "gsm8k_train", lambda: [(_words(60, f"q{i}_"), _words(90, f"a{i}_") + "\n#### 1")
                                                           for i in range(40)])
    documents = [_words(3000, f"doc{i}_") for i in range(sum(workloads.DOCQA_DOCUMENTS.values()))]
    monkeypatch.setattr(workloads, "documents", lambda tok, n: documents[:n])
    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _: _Tokenizer())))
    monkeypatch.setattr(sys, "argv", ["make_spec_workloads.py", "--model", "m", "--out", str(tmp_path)])
    workloads.main()

    def prompts(name):
        return [json.loads(line)["prompt"] for line in (tmp_path / name).read_text().splitlines()]

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert {"alpaca_c64.jsonl", "gsm8k_think_c16.jsonl", "long_c16.jsonl", "warmup.jsonl"} <= set(manifest["files"])
    assert manifest["fewshot"]["tokens"] >= workloads.FEWSHOT_TOKENS

    # fewshot: one prefix of worked examples, then questions no other GSM8K file asks.
    gsm8k_asked = {p for name in ("gsm8k_c1", "gsm8k_c16", "gsm8k_think_c1", "gsm8k_think_c16")
                   for p in prompts(f"{name}.jsonl")}
    for level, count in workloads.LEVELS["fewshot"].items():
        texts = prompts(f"fewshot_c{level}.jsonl")
        assert len(texts) == count
        heads = {t.split("Now solve this one.")[0] for t in texts}
        assert len(heads) == 1 and len(heads.pop().split()) >= workloads.FEWSHOT_TOKENS
        for text in texts:
            question = text.split("Question: ")[-1].split("<|im_end|>")[0]
            assert not any(question + "<|im_end|>" in asked for asked in gsm8k_asked)
    all_fewshot = [t for level in workloads.LEVELS["fewshot"] for t in prompts(f"fewshot_c{level}.jsonl")]
    assert len(set(all_fewshot)) == len(all_fewshot)

    # docqa: a level's documents are its own, asked about in rounds.
    seen = set()
    for level, count in workloads.LEVELS["docqa"].items():
        texts = prompts(f"docqa_c{level}.jsonl")
        articles = workloads.DOCQA_DOCUMENTS[level]
        assert len(texts) == count
        docs = [t.split("\n\n")[0].removeprefix("<|im_start|>user\n") for t in texts]
        assert docs[:articles] == docs[articles : 2 * articles]
        assert len(set(docs)) == articles and not seen & set(docs)
        seen |= set(docs)
        assert texts[0].split("\n\n")[1].startswith(workloads.DOCQA_QUESTIONS[0])
        assert texts[articles].split("\n\n")[1].startswith(workloads.DOCQA_QUESTIONS[1])
