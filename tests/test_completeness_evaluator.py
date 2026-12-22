from src.agents.completeness_evaluator import CompletenessEvaluator
from src.agents.graph import _round_robin_evidence


def test_completeness_flags_missing_encoder_decoder():
    evaluator = CompletenessEvaluator()
    report = evaluator.evaluate(
        [
            {"question": "What are the key components of the Transformer architecture?"},
            {"question": "How does the Self-Attention mechanism work?"},
            {"question": "What is the role of the Encoder and Decoder in the Transformer?"},
        ],
        [
            {"text": "The Transformer architecture consists of six identical layers."},
            {"text": "The architecture uses residual connections and feed-forward networks."},
            {"text": "It uses multi-head attention in the decoder."},
        ],
    )
    assert report["status"] == "incomplete"
    assert report["checks"][2]["status"] == "missing_coverage"


def test_completeness_accepts_covered_subquestions():
    evaluator = CompletenessEvaluator()
    report = evaluator.evaluate(
        [
            {"question": "What are the key components of the Transformer architecture?"},
            {"question": "How does the Self-Attention mechanism work?"},
            {"question": "What is the role of the Encoder and Decoder in the Transformer?"},
        ],
        [
            {"text": "The Transformer architecture has an encoder and decoder."},
            {"text": "Self-attention allows tokens to attend to other tokens."},
            {"text": "The encoder processes input and the decoder generates output."},
        ],
    )
    assert report["status"] == "complete"


def test_round_robin_interleaves_question_evidence():
    groups = [
        {"question": "q1", "evidence": [{"content": "q1-a"}, {"content": "q1-b"}]},
        {"question": "q2", "evidence": [{"content": "q2-a"}, {"content": "q2-b"}]},
        {"question": "q3", "evidence": [{"content": "q3-a"}]},
    ]
    result = _round_robin_evidence(groups)
    assert [item["content"] for item in result] == [
        "q1-a", "q2-a", "q3-a", "q1-b", "q2-b"
    ]
