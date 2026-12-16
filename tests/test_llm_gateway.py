"""
Unit tests for services/llm_gateway.py (reusable LLM Gateway).
Tests dynamic model routing, text condensation, JSON sanitization, and multi-provider failover.
"""

import unittest
from unittest.mock import MagicMock, patch

from services.llm_gateway import (
    LLMGateway,
    get_llm_gateway,
    safe_extract_json,
    condense_head_tail,
)


class TestLLMGatewaySanitization(unittest.TestCase):
    """Tests safe_extract_json and condense_head_tail helpers."""

    def test_safe_extract_json_clean(self):
        result = safe_extract_json('{"status": "ok", "score": 95}')
        self.assertEqual(result, {"status": "ok", "score": 95})

    def test_safe_extract_json_markdown_block(self):
        raw = """Here is the audit result:
```json
{
  "overall_score": 88,
  "status": "PASS"
}
```
Hope this helps!"""
        result = safe_extract_json(raw)
        self.assertEqual(result["overall_score"], 88)
        self.assertEqual(result["status"], "PASS")

    def test_safe_extract_json_with_think_tags(self):
        raw = """<think>
Internal chain of thought reasoning...
Checking Kenyan DPA principles...
</think>
{
  "overall_score": 90,
  "compliant": true
}"""
        result = safe_extract_json(raw)
        self.assertEqual(result["overall_score"], 90)
        self.assertTrue(result["compliant"])

    def test_safe_extract_json_trailing_commas(self):
        raw = '{"name": "Kenya Corp", "items": [1, 2, 3, ], "nested": {"a": 1, }, }'
        result = safe_extract_json(raw)
        self.assertEqual(result["name"], "Kenya Corp")
        self.assertEqual(result["items"], [1, 2, 3])

    def test_safe_extract_json_empty_or_invalid(self):
        with self.assertRaises(ValueError):
            safe_extract_json("")
        with self.assertRaises(ValueError):
            safe_extract_json("not valid json at all")

    def test_condense_head_tail_short(self):
        short = "A" * 5000
        self.assertEqual(condense_head_tail(short, 4500, 4000), short)

    def test_condense_head_tail_long(self):
        text = "START_" + ("M" * 10000) + "_END"
        condensed = condense_head_tail(text, head_chars=200, tail_chars=200)
        self.assertTrue(condensed.startswith("START_"))
        self.assertTrue(condensed.endswith("_END"))
        self.assertIn("CONDENSED FOR TOKEN WINDOW", condensed)
        self.assertTrue(len(condensed) < len(text))


class TestLLMGatewayRouting(unittest.TestCase):
    """Tests model routing and candidate chain building."""

    def setUp(self):
        self.gateway = LLMGateway(
            groq_api_key="test-groq-key",
            gemini_api_key="test-gemini-key",
            groq_base_url="https://api.groq.com/openai/v1",
            gemini_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    def test_candidate_chain_short_input(self):
        """Short documents (<= 9000 chars) should prioritize Groq gpt-oss models first."""
        chain = self.gateway.get_candidate_chain(input_length=5000)
        self.assertTrue(len(chain) >= 2)
        self.assertEqual(chain[0]["provider"], "groq/openai")
        self.assertIn("gpt-oss", chain[0]["model"])
        # Gemini appears later in chain as fallback
        providers = [t["provider"] for t in chain]
        self.assertIn("gemini", providers)

    def test_candidate_chain_long_input(self):
        """Long documents (> 9000 chars) should prioritize Gemini 1M-window models first."""
        chain = self.gateway.get_candidate_chain(input_length=25000)
        self.assertTrue(len(chain) >= 2)
        self.assertEqual(chain[0]["provider"], "gemini")
        self.assertEqual(chain[0]["model"], "gemini-3.5-flash-lite")
        # Groq appears as secondary fallback
        providers = [t["provider"] for t in chain]
        self.assertIn("groq/openai", providers)


class TestLLMGatewayExecution(unittest.TestCase):
    """Tests generate_json and generate_text with mocks."""

    def setUp(self):
        self.gateway = LLMGateway(
            groq_api_key="test-groq-key",
            gemini_api_key="test-gemini-key",
        )

    @patch("openai.OpenAI")
    def test_generate_json_gemini_native_json_mode(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content='{"status": "audited", "score": 95}'))
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        # Long text triggers Gemini first
        parsed, model = self.gateway.generate_json(
            system_prompt="Auditor system prompt",
            user_content="Audit this: {document_text}",
            document_text="Detailed policy text " * 500
        )

        self.assertEqual(parsed, {"status": "audited", "score": 95})
        self.assertEqual(model, "gemini-3.5-flash-lite")

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        self.assertEqual(call_kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(call_kwargs["max_tokens"], 8192)

    @patch("openai.OpenAI")
    def test_generate_text_markdown(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="# Bespoke Privacy Policy\n\nSection 1..."))
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        text, model = self.gateway.generate_text(
            system_prompt="Legal drafter",
            user_content="Redraft policy: {document_text}",
            document_text="Original text"
        )

        self.assertIn("# Bespoke Privacy Policy", text)
        self.assertTrue(mock_client.chat.completions.create.called)

    def test_dynamic_timeout_calculation(self):
        """Verifies _calculate_timeout scales based on provider and character length."""
        # Groq (any length): 15.0s
        self.assertEqual(self.gateway._calculate_timeout(is_gemini=False, input_len=1000), 15.0)
        self.assertEqual(self.gateway._calculate_timeout(is_gemini=False, input_len=50000), 15.0)

        # Gemini: small (<9k) -> 25.0s, medium (9k-20k) -> 35.0s, large (>=20k) -> 45.0s
        self.assertEqual(self.gateway._calculate_timeout(is_gemini=True, input_len=5000), 25.0)
        self.assertEqual(self.gateway._calculate_timeout(is_gemini=True, input_len=12000), 35.0)
        self.assertEqual(self.gateway._calculate_timeout(is_gemini=True, input_len=45000), 45.0)

    def test_timeout_exception_fallback_not_generic_exception(self):
        """Verifies TimeoutException fallback does not mistakenly capture ValueError as a timeout."""
        from services.llm_gateway import TimeoutException
        self.assertFalse(issubclass(ValueError, TimeoutException))

    def test_groq_reasoning_models_max_tokens_expanded(self):
        """Verifies Groq reasoning models allocate 8192 tokens and dead llama-3.3-70b-versatile is removed."""
        chain = self.gateway.get_candidate_chain(input_length=1000)
        groq_targets = [t for t in chain if "groq" in t["provider"]]
        groq_models = [t["model"] for t in groq_targets]
        self.assertNotIn("llama-3.3-70b-versatile", groq_models)
        self.assertEqual(groq_models, ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"])
        for t in groq_targets:
            if "gpt-oss" in t["model"].lower():
                self.assertEqual(t["max_tokens"], 8192)
            elif "llama" in t["model"].lower():
                self.assertIsNone(t.get("reasoning_effort"))

    def test_json_audit_cross_provider_fallback_order_and_timeouts(self):
        """Verifies exact JSON audit fallback order: #1 Gemini primary -> Groq (no dead 70b) -> Fallback Gemini (15s timeout)."""
        chain = self.gateway.get_candidate_chain(input_length=5000, for_json_audit=True)
        models = [t["model"] for t in chain]
        providers = [t["provider"] for t in chain]
        self.assertEqual(
            models[:5],
            [
                "gemini-3.5-flash-lite",
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "llama-3.1-8b-instant",
                "gemini-3.5-flash",
            ],
        )
        self.assertEqual(providers[:4], ["gemini", "groq/openai", "groq/openai-fallback", "groq"])
        self.assertEqual(chain[1].get("reasoning_effort"), "medium")
        # Fallback Gemini models use 15s timeout
        self.assertTrue(chain[4].get("is_fallback_gemini"))
        self.assertEqual(self.gateway._calculate_timeout(True, 15000, is_fallback_gemini=True), 15.0)

    @patch("openai.OpenAI")
    def test_groq_413_immediate_failover_to_gpt_oss_20b(self, mock_openai_cls):
        """Verifies HTTP 413 Payload Too Large on gpt-oss-120b fails over directly to openai/gpt-oss-20b."""
        groq_only = LLMGateway(
            groq_api_key="test-groq-key",
            gemini_api_key="",
            groq_base_url="https://api.groq.com/openai/v1",
        )
        err_413 = Exception("Error code: 413 - Request too large for model: Limit 8000 TPM, Requested 8171")
        setattr(err_413, "status_code", 413)

        mock_success = MagicMock()
        mock_success.choices = [
            MagicMock(message=MagicMock(content='{"overall_score": 88, "violations": []}'))
        ]

        mock_client = MagicMock()
        # Call 1 (gpt-oss-120b) -> 413, Call 2 (openai/gpt-oss-20b) -> OK
        mock_client.chat.completions.create.side_effect = [err_413, mock_success]
        mock_openai_cls.return_value = mock_client

        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False), \
             patch("services.rag_auditor.GEMINI_API_KEY", "", create=True):
            parsed, model_used = groq_only.generate_json(
                system_prompt="Audit prompt",
                user_content="Policy: {document_text}",
                document_text="Privacy clause. " * 200,
            )

        self.assertEqual(model_used, "openai/gpt-oss-20b")
        self.assertEqual(parsed["overall_score"], 88)
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)

    @patch("openai.OpenAI")
    def test_generate_text_prioritizes_gemini_first_and_falls_back_to_groq_on_503(self, mock_openai_cls):
        """Verifies bespoke redraft text generation calls gemini-3.5-flash-lite first, failing over to Groq on 503."""
        err_503 = Exception("Error code: 503 - Service Unavailable")
        setattr(err_503, "status_code", 503)

        mock_success = MagicMock()
        mock_success.choices = [MagicMock(message=MagicMock(content="# Full 11-Section Privacy Policy"))]

        mock_client = MagicMock()
        # Call 1 (gemini-3.5-flash-lite) -> 503, Call 2 (openai/gpt-oss-120b) -> OK
        mock_client.chat.completions.create.side_effect = [err_503, mock_success]
        mock_openai_cls.return_value = mock_client

        text, model_used = self.gateway.generate_text(
            system_prompt="Legal drafter",
            user_content="Draft policy: {document_text}",
            max_output_tokens=3600,
            document_text="Short business context",
        )

        self.assertEqual(model_used, "openai/gpt-oss-120b")
        self.assertIn("Full 11-Section Privacy Policy", text)
        call1_kwargs = mock_client.chat.completions.create.call_args_list[0][1]
        call2_kwargs = mock_client.chat.completions.create.call_args_list[1][1]
        self.assertEqual(call1_kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call1_kwargs["max_tokens"], 8192)
        self.assertEqual(call2_kwargs["model"], "openai/gpt-oss-120b")
        self.assertEqual(call2_kwargs["max_tokens"], 16384)

    @patch("openai.OpenAI")
    def test_generate_text_groq_skips_dead_llama_70b_directly_to_gpt_oss_20b(self, mock_openai_cls):
        """Verifies Groq-only text generation fails over directly from gpt-oss-120b to gpt-oss-20b (no dead 70b)."""
        groq_only = LLMGateway(
            groq_api_key="test-groq-key",
            gemini_api_key="",
            groq_base_url="https://api.groq.com/openai/v1",
        )
        err_413 = Exception("Error code: 413 - Request too large")
        setattr(err_413, "status_code", 413)
        mock_success = MagicMock()
        mock_success.choices = [MagicMock(message=MagicMock(content="# Full 11-Section Privacy Policy"))]

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [err_413, mock_success]
        mock_openai_cls.return_value = mock_client

        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False), \
             patch("services.rag_auditor.GEMINI_API_KEY", "", create=True):
            text, model_used = groq_only.generate_text(
                system_prompt="Legal drafter",
                user_content="Draft policy: {document_text}",
                max_output_tokens=3600,
                document_text="Short business context",
            )

        self.assertEqual(model_used, "openai/gpt-oss-20b")
        self.assertIn("Full 11-Section Privacy Policy", text)
        call1_kwargs = mock_client.chat.completions.create.call_args_list[0][1]
        call2_kwargs = mock_client.chat.completions.create.call_args_list[1][1]
        self.assertEqual(call1_kwargs["model"], "openai/gpt-oss-120b")
        self.assertEqual(call1_kwargs["max_tokens"], 16384)
        self.assertEqual(call2_kwargs["model"], "openai/gpt-oss-20b")


if __name__ == "__main__":
    unittest.main()
