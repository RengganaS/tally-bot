from datetime import datetime
from decimal import Decimal
from unittest.mock import MagicMock, patch
import pytest
from google.genai import errors

from src.bot import format_idr, render_bar
from src.db import record_transfer
from src.llm_parser import MODEL_CHAIN, ParsedFinanceIntent, parse_message


# 1. Formatting & Visual Helper Edge Cases
def test_format_idr_edge_cases():
    assert format_idr(Decimal("0")) == "Rp 0"
    assert format_idr(Decimal("500")) == "Rp 500"
    assert format_idr(Decimal("1500000")) == "Rp 1.500.000"
    assert format_idr(Decimal("28500.49")) == "Rp 28.500"


def test_render_bar_boundaries():
    assert render_bar(0.0) == "░░░░░░░░░░"
    assert render_bar(50.0) == "█████░░░░░"
    assert render_bar(100.0) == "██████████"


# 2. Same-Account Transfer Guard
def test_record_transfer_same_account_raises():
    with pytest.raises(ValueError, match="Source and destination accounts must be different"):
        record_transfer(
            amount=Decimal("50000"),
            from_account_name="BCA",
            to_account_name="bca",  # Case-insensitive duplicate check
            note="Self transfer",
            raw_message="transfer 50k dari BCA ke bca",
        )


# 3. LLM Fallback Chain on 503 Spike
@patch("src.llm_parser.client.models.generate_content")
def test_llm_fallback_on_503_spike(mock_generate):
    # First model raises 503 UNAVAILABLE; second model succeeds
    mock_503 = errors.APIError(
        code=503,
        response_json={"error": {"message": "High demand", "status": "UNAVAILABLE"}},
    )
    valid_json = ParsedFinanceIntent(
        intent="record_transaction",
        tx_type="expense",
        amount=30000,
        account="BCA",
        category="Food",
        note="Nasi goreng",
    ).model_dump_json()

    success_resp = MagicMock()
    success_resp.text = valid_json

    mock_generate.side_effect = [mock_503, success_resp]

    result = parse_message("nasgor 30k bca", ["BCA", "Dana"], ["Food", "Other"])
    assert result.intent == "record_transaction"
    assert result.amount == 30000
    assert mock_generate.call_count == 2
    assert mock_generate.call_args_list[0].kwargs["model"] == MODEL_CHAIN[0]
    assert mock_generate.call_args_list[1].kwargs["model"] == MODEL_CHAIN[1]


# 4. Empty Gemini Response Guard
@patch("src.llm_parser.client.models.generate_content")
def test_llm_empty_response_raises(mock_generate):
    empty_resp = MagicMock()
    empty_resp.text = None
    mock_generate.return_value = empty_resp

    with pytest.raises(ValueError, match="empty response"):
        parse_message("makan 20k bca", ["BCA"], ["Food"])


# 5. January -> December Year Rollover for "bulan lalu"
@patch("src.llm_parser.datetime")
@patch("src.llm_parser.client.models.generate_content")
def test_january_rollover_prompt_anchor(mock_generate, mock_datetime):
    mock_datetime.now.return_value = datetime(2027, 1, 15, 10, 0)

    valid_json = ParsedFinanceIntent(
        intent="check_summary",
        year=2026,
        month=12,
    ).model_dump_json()
    resp = MagicMock()
    resp.text = valid_json
    mock_generate.return_value = resp

    parse_message("rekap bulan lalu", ["BCA"], ["Food"])
    sys_prompt = mock_generate.call_args.kwargs["config"].system_instruction
    assert '"bulan lalu" / "last month": year=2026, month=12' in sys_prompt