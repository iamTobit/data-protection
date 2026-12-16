"""
Comprehensive Test Suite for Kenyan ODPC Compliance Auditor SaaS.
Tests:
1. Phone number formatting for Safaricom Daraja M-Pesa.
2. Daraja callback parsing and validation.
3. HTML cleaning and text extraction.
4. Deterministic 384-dimensional embedding normalization.
5. Statutory compliance evaluation engine and teaser generation.
6. Flask application route handling.
"""

import os
import sys
import unittest
import json
from unittest.mock import patch, MagicMock

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.mpesa import format_phone_number, generate_stk_password, parse_mpesa_callback
from services.rag_auditor import (
    clean_html_text, 
    _deterministic_384d_embedding, 
    generate_embedding,
    _audit_with_heuristics, 
    create_teaser_summary,
    extract_clean_entity_and_domain,
    get_candidate_llm_targets
)
import app as flask_app_module


class TestMpesaService(unittest.TestCase):
    """Test Safaricom Daraja Lipa Na M-Pesa functionality."""

    def test_phone_formatting(self):
        """Tests that Kenyan phone formats are normalized to 254XXXXXXXXX."""
        self.assertEqual(format_phone_number("0712345678"), "254712345678")
        self.assertEqual(format_phone_number("0112345678"), "254112345678")
        self.assertEqual(format_phone_number("+254712345678"), "254712345678")
        self.assertEqual(format_phone_number("254712345678"), "254712345678")
        self.assertEqual(format_phone_number("712345678"), "254712345678")
        self.assertEqual(format_phone_number("0712-345-678"), "254712345678")

        with self.assertRaises(ValueError):
            format_phone_number("12345")

        with self.assertRaises(ValueError):
            format_phone_number("0201234567")  # Landline

    def test_stk_password_generation(self):
        """Verifies base64 STK push password generation."""
        pwd = generate_stk_password("174379", "bfb279f9aa9bdbcf", "20261121170000")
        self.assertTrue(isinstance(pwd, str))
        self.assertTrue(len(pwd) > 20)

    def test_parse_mpesa_callback_success(self):
        """Verifies successful Safaricom callback parsing."""
        callback_payload = {
            "Body": {
                "stkCallback": {
                    "MerchantRequestID": "29115-34620561-1",
                    "CheckoutRequestID": "ws_CO_19122026102115052",
                    "ResultCode": 0,
                    "ResultDesc": "The service request is processed successfully.",
                    "CallbackMetadata": {
                        "Item": [
                            {"Name": "Amount", "Value": 1000.00},
                            {"Name": "MpesaReceiptNumber", "Value": "SHG78291AA"},
                            {"Name": "TransactionDate", "Value": 20261121171000},
                            {"Name": "PhoneNumber", "Value": 254712345678}
                        ]
                    }
                }
            }
        }
        res = parse_mpesa_callback(callback_payload)
        self.assertTrue(res["success"])
        self.assertEqual(res["result_code"], 0)
        self.assertEqual(res["checkout_request_id"], "ws_CO_19122026102115052")
        self.assertEqual(res["mpesa_receipt_number"], "SHG78291AA")
        self.assertEqual(res["amount"], 1000.0)
        self.assertEqual(res["phone_number"], "254712345678")

    def test_parse_mpesa_callback_failure(self):
        """Verifies cancelled or failed M-Pesa transaction parsing."""
        failed_payload = {
            "Body": {
                "stkCallback": {
                    "MerchantRequestID": "29115-34620561-1",
                    "CheckoutRequestID": "ws_CO_FAILED_123",
                    "ResultCode": 1032,
                    "ResultDesc": "Request cancelled by user."
                }
            }
        }
        res = parse_mpesa_callback(failed_payload)
        self.assertFalse(res["success"])
        self.assertEqual(res["result_code"], 1032)
        self.assertEqual(res["checkout_request_id"], "ws_CO_FAILED_123")
        self.assertIsNone(res["mpesa_receipt_number"])


class TestRAGAuditor(unittest.TestCase):
    """Test text cleaning, 384d embedding generation, and legal heuristics."""

    def test_clean_html_text(self):
        """Tests that scripts, styles, and tags are cleaned."""
        html = """
        <html>
            <head><script>alert('bad');</script><style>.bad{color:red;}</style></head>
            <body>
                <header><nav><a href='/'>Home</a></nav></header>
                <h1>Nairobi E-Commerce Privacy Notice</h1>
                <p>We collect your personal information to fulfill orders and send marketing SMS.</p>
                <footer><p>Copyright 2026</p></footer>
            </body>
        </html>
        """
        cleaned = clean_html_text(html)
        self.assertNotIn("alert('bad')", cleaned)
        self.assertNotIn(".bad", cleaned)
        self.assertIn("Nairobi E-Commerce Privacy Notice", cleaned)
        self.assertIn("marketing SMS", cleaned)

    def test_deterministic_384d_embedding(self):
        """Verifies 384-dimensional normalized vector generation."""
        text = "Conditions of consent under Section 32 of Kenya Data Protection Act 2019"
        vec = _deterministic_384d_embedding(text)
        self.assertEqual(len(vec), 384)
        
        # Check L2 normalization: sum(x^2) should be approximately 1.0
        norm_sq = sum(x * x for x in vec)
        self.assertAlmostEqual(norm_sq, 1.0, places=4)

    def test_heuristic_audit_and_teaser(self):
        """Tests statutory compliance evaluation on a non-compliant policy."""
        non_compliant_text = """
        Privacy Policy of QuickLoans Kenya.
        We access your contacts and send you daily promotional SMS without opt-out.
        We store your data indefinitely for business archives.
        All data is hosted in foreign cloud servers with no specific safeguards.
        """
        report = _audit_with_heuristics(non_compliant_text, [], "QuickLoans Kenya")
        
        self.assertEqual(report["risk_level"], "High")
        self.assertTrue(len(report["violations"]) >= 3)
        self.assertTrue(any("37" in v["citation"] for v in report["violations"]))
        self.assertTrue(any("39" in v["citation"] for v in report["violations"]))
        self.assertIn("complaints@odpc.go.ke", report["compliant_policy_draft"])

        # Test teaser generation
        teaser = create_teaser_summary(report)
        self.assertEqual(teaser["risk_level"], "High")
        self.assertIsNotNone(teaser["unlocked_first_violation"])
        self.assertTrue(teaser["locked_count"] >= 2)

    def test_extract_clean_entity_and_domain_filename_noise(self):
        """Verifies filenames with Appendix and codes don't become fake domains."""
        filename = "Kabu 13010.Appendix I Kabarak University Data Privacy Statement (1).pdf"
        entity, domain = extract_clean_entity_and_domain(filename, "Kabarak University collects student records. Contact: info@kabarak.ac.ke")
        self.assertEqual(entity, "Kabarak University")
        self.assertEqual(domain, "kabarak.ac.ke")
        self.assertNotIn("13010", domain)
        self.assertNotIn("appendix", domain)

    def test_extract_clean_entity_and_domain_naked_url(self):
        """Verifies naked domain or clean URL extraction."""
        entity, domain = extract_clean_entity_and_domain("https://aarhospital.com/privacy-policy")
        self.assertEqual(domain, "aarhospital.com")
        self.assertIn("Aarhospital", entity)

    def test_section_63_exact_wording_and_conditional_dpo(self):
        """Verifies Section 63 contains 'whichever is lower' and DPO is conditional under Section 24."""
        non_compliant_text = """
        Privacy Policy of BetaShop Kenya.
        We access your contacts and send you daily promotional SMS without opt-out.
        """
        report = _audit_with_heuristics(non_compliant_text, [], "BetaShop Kenya")
        # Section 63 exact statutory wording test
        self.assertIn("whichever is lower", report["executive_summary"])
        self.assertIn("5,000,000", report["executive_summary"])
        self.assertNotIn("whichever is higher", report["executive_summary"])

        # Conditional DPO test
        rights_violation = next((v for v in report["violations"] if "Incomplete Enumeration" in v.get("title", "")), None)
        self.assertIsNotNone(rights_violation)
        self.assertIn("where mandatory under Section 24", rights_violation["recommended_fix"])

    @patch("services.rag_auditor.GEMINI_API_KEY", "test-gemini-key")
    @patch("services.rag_auditor.LLM_PROVIDER", "gemini")
    def test_multi_provider_gemini_priority(self):
        """Verifies Gemini is prioritized when LLM_PROVIDER=gemini."""
        import services.rag_auditor as rag
        targets = rag.get_candidate_llm_targets()
        self.assertTrue(len(targets) > 0)
        self.assertEqual(targets[0]["provider"], "gemini")
        self.assertEqual(targets[0]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(targets[0]["api_key"], "test-gemini-key")
        self.assertIn("googleapis.com", targets[0]["base_url"])

    @patch("services.rag_auditor.GEMINI_API_KEY", "test-gemini-key")
    @patch("services.rag_auditor.LLM_PROVIDER", "openai")
    @patch("services.rag_auditor.LLM_API_KEY", "test-groq-key")
    def test_multi_provider_gemini_fallback(self):
        """Verifies Gemini is included as fallback with trailing slash."""
        import services.rag_auditor as rag
        targets = rag.get_candidate_llm_targets()
        models = [t["model"] for t in targets]
        self.assertIn("gemini-3.5-flash", models)
        self.assertIn("gemini-3.8-flash", models)
        self.assertIn("gemini-3.5-flash-lite", models)
        gemini_targets = [t for t in targets if t["provider"] == "gemini"]
        self.assertTrue(len(gemini_targets) >= 1)
        for gt in gemini_targets:
            self.assertTrue(gt["base_url"].endswith("/"), f"Gemini base_url must end with trailing slash: {gt['base_url']}")
            self.assertEqual(gt["base_url"], "https://generativelanguage.googleapis.com/v1beta/openai/")

    def test_unedited_template_placeholders_detection(self):
        """Verifies raw [Insert ...] placeholders downgrade Criterion 1 to FAIL (0 pts) and add High gap."""
        policy_with_placeholders = """
        Privacy Notice of EMA Advocates. Located in Nairobi, Kenya.
        Contact us at [Insert Email Address] or phone [Insert Phone Number].
        We process client legal data under advocate service contracts. We do not transfer overseas.
        """
        report = _audit_with_heuristics(policy_with_placeholders, [], "EMA Advocates")
        crit_1 = next((c for c in report["core_criteria"] if c["key"] == "data_controller_identity"), None)
        self.assertIsNotNone(crit_1)
        self.assertEqual(crit_1["status"], "FAIL")
        self.assertEqual(crit_1["score"], 0)
        placeholder_violation = next((v for v in report["violations"] if "Placeholder" in v["title"]), None)
        self.assertIsNotNone(placeholder_violation)
        self.assertEqual(placeholder_violation["severity"], "High")
        self.assertTrue(report["overall_score"] <= 65)

    def test_determine_risk_level_standardization(self):
        """Verifies deterministic risk_level calculation overrides loose labels based on score and severity."""
        from services.rag_auditor import determine_risk_level

        # >= 85 and zero Critical/High gaps -> Low
        self.assertEqual(determine_risk_level(85, []), "Low")
        self.assertEqual(determine_risk_level(95, [{"severity": "Medium"}, {"severity": "Low"}]), "Low")

        # >= 85 with a High gap -> Medium
        self.assertEqual(determine_risk_level(90, [{"severity": "High"}]), "Medium")
        self.assertEqual(determine_risk_level(95, [{"severity": "Low"}, {"severity": "High"}]), "Medium")

        # >= 85 with a Critical gap -> Medium (capped at Medium)
        self.assertEqual(determine_risk_level(95, [{"severity": "Critical"}]), "Medium")

        # 55 <= score <= 84 -> Strictly Medium (regardless of Critical or High gaps)
        self.assertEqual(determine_risk_level(55, []), "Medium")
        self.assertEqual(determine_risk_level(84, []), "Medium")
        self.assertEqual(determine_risk_level(70, [{"severity": "Medium"}]), "Medium")
        self.assertEqual(determine_risk_level(70, [{"severity": "High"}]), "Medium")
        self.assertEqual(determine_risk_level(67, [{"severity": "Critical"}]), "Medium")
        self.assertEqual(determine_risk_level(70, [{"severity": "Critical"}]), "Medium")

        # < 55 -> High (always)
        self.assertEqual(determine_risk_level(54, []), "High")
        self.assertEqual(determine_risk_level(30, [{"severity": "Low"}]), "High")
        self.assertEqual(determine_risk_level(0, []), "High")

    def test_save_audit_report_uses_clean_entity_over_noisy_filename(self):
        """Verifies save_audit_report saves clean entity name instead of raw noisy filename."""
        import app as flask_app
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = {"id": "mock-uuid-1234"}
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_conn
        mock_cm.__exit__.return_value = False

        with patch("app.get_db_connection", return_value=mock_cm):
            # Test when target is a raw PDF filename with Appendix noise
            raw_filename = "Kabu 13010.Appendix I Kabarak University Data Privacy Statement (1).pdf"
            audit_result = {
                "risk_level": "Medium",
                "compliant_rewrite": "# Compliant Draft",
                "full_report": {
                    "entity_name": "Kabarak University",
                    "domain": "kabarak.ac.ke",
                    "overall_score": 75,
                    "violations": []
                },
                "teaser_summary": {
                    "entity_name": "Kabarak University"
                }
            }
            flask_app.save_audit_report(raw_filename, "Sample policy text for Kabarak", audit_result)
            
            # Check what target_url_or_name was passed to INSERT
            self.assertTrue(mock_cursor.execute.called)
            execute_args = mock_cursor.execute.call_args[0]
            inserted_params = execute_args[1]
            saved_target_name = inserted_params[0]
            self.assertEqual(saved_target_name, "Kabarak University")

    def test_auto_convert_unrepresented_partial_fail_criteria_to_gaps(self):
        """Verifies unrepresented FAIL/PARTIAL criteria are converted to Medium gap cards when gaps < 2 and score < 90."""
        from services.rag_auditor import run_compliance_audit

        mock_llm_report = {
            "overall_score": 75,
            "core_criteria": [
                {
                    "key": "data_controller_identity",
                    "name": "Data Controller Identity & Physical Address (Sec 24, 29)",
                    "status": "PASS",
                    "score": 10,
                    "finding": "Identity provided."
                },
                {
                    "key": "retention_schedule",
                    "name": "Concrete Data Retention Schedule & Disposal (Sec 39, Reg 19)",
                    "status": "PARTIAL",
                    "score": 5,
                    "finding": "General retention language used without concrete statutory periods."
                },
                {
                    "key": "children_data_protection",
                    "name": "Protection of Minors & Age 18 Verification (Sec 33)",
                    "status": "PARTIAL",
                    "score": 5,
                    "finding": "Missing age verification safeguards."
                }
            ],
            "violations": []
        }

        sample_doc = "This is a valid privacy policy document for Test Org that meets the minimum length requirement for compliance auditing under Kenyan DPA."
        with patch("services.rag_auditor._audit_with_llm", return_value=mock_llm_report), \
             patch("services.rag_auditor.get_candidate_llm_targets", return_value=[{"model": "test"}]):
            res = run_compliance_audit(sample_doc, "Test Org")
            full_rep = res["full_report"]
            gaps = full_rep.get("violations", [])
            self.assertGreaterEqual(len(gaps), 2)
            self.assertTrue(any("Retention" in g["title"] for g in gaps))
            self.assertTrue(any("Minors" in g["title"] or "Children" in g["title"] for g in gaps))
            for g in gaps:
                self.assertEqual(g["severity"], "Medium")

    def test_audit_cache_version_is_v16(self):
        """Verifies AUDIT_CACHE_VERSION is bumped to v16 in app.py."""
        import app as flask_app
        self.assertEqual(flask_app.AUDIT_CACHE_VERSION, "v16")

    def test_verified_contacts_extraction_and_zero_odpc_id_hallucination(self):
        """Verifies _extract_verified_contacts, ODPC registration number safeguards, and no SCC in index.html."""
        from services.rag_auditor import _extract_verified_contacts
        import re

        sample_policy = """
        ABC Logistics Kenya
        Our headquarters: Freedom Heights Mall, 4th Floor, Langata Road, Nairobi
        P.O. Box 45210-00100 Nairobi, Kenya.
        Call our dispatch team on +254 712 334 455 or WhatsApp +254 722 998 877.
        For data inquiries, contact privacy@abclogistics.co.ke or info@abclogistics.co.ke.
        Dummy emails like complaints@odpc.go.ke or test@example.com should be ignored.
        """
        extracted = _extract_verified_contacts(sample_policy)
        self.assertIn("privacy@abclogistics.co.ke", extracted["emails"])
        self.assertIn("info@abclogistics.co.ke", extracted["emails"])
        self.assertNotIn("complaints@odpc.go.ke", extracted["emails"])
        self.assertNotIn("test@example.com", extracted["emails"])

        # Check phone extraction
        self.assertTrue(any("712" in p or "722" in p for p in extracted["phones"]))

        # Check location lines extraction
        self.assertTrue(any("Freedom Heights Mall" in loc or "Langata Road" in loc for loc in extracted["locations"]))
        self.assertTrue(any("P.O. Box 45210" in loc for loc in extracted["locations"]))

        # Check templates/index.html has zero "Standard Contractual Clauses"
        with open("templates/index.html", "r", encoding="utf-8") as f:
            index_html = f.read()
        self.assertNotIn("Standard Contractual Clauses", index_html)

        # Check templates/report.html has the customization tip banner
        with open("templates/report.html", "r", encoding="utf-8") as f:
            report_html = f.read()
        self.assertIn("Customization Guide Tip Banner", report_html)
        self.assertIn("Review this tailored compliance draft against your internal operations", report_html)

    def test_kenyan_accuracy_rules_sha_and_section_34(self):
        """Verifies SHA (never NHIF), Section 34 & Reg 11 restriction citation, and zero contact hallucination."""
        from services.rag_auditor import generate_static_policy_draft, extract_primary_contact_email

        # 1. Verify extract_primary_contact_email returns placeholder if no email present in source
        no_email_text = "This policy text contains no contact email address at all."
        self.assertEqual(extract_primary_contact_email(no_email_text, "example.co.ke"), "[Insert Official Contact Email]")
        with_email_text = "Contact us at privacy@kenyaorg.co.ke for assistance."
        self.assertEqual(extract_primary_contact_email(with_email_text, "kenyaorg.co.ke"), "privacy@kenyaorg.co.ke")

        # 2. Verify all static templates contain Section 34 & Reg 11 for Restriction of Processing
        sectors = [
            ("Kabarak University", "kabarak.ac.ke"),
            ("Avenue Hospital", "avenuehealthcare.com"),
            ("Zenka Digital", "zenka.co.ke"),
            ("Jumia Kenya", "jumia.co.ke"),
            ("Corporate Consulting", "corpconsult.co.ke")
        ]
        for name, domain in sectors:
            draft = generate_static_policy_draft(name, domain)
            self.assertIn("Section 34 & Regulation 11", draft, f"Missing Section 34 & Reg 11 in {name}")
            self.assertNotIn("NHIF", draft, f"Found defunct NHIF in {name}")
            self.assertTrue(
                any(marker in draft for marker in (
                    "[Insert Registered Physical Address]",
                    "[Insert Registered Campus Physical Address]",
                    "[Insert Healthcare Facility Physical Address]",
                    "[Insert Physical Store / Office Address]"
                )),
                f"Missing physical address placeholder in {name}"
            )
            self.assertIn("[Insert Official Contact Email]", draft, f"Missing placeholder email in {name}")

        # 3. Verify Healthcare references SHA
        hc_draft = generate_static_policy_draft("Avenue Hospital", "avenuehealthcare.com")
        self.assertIn("SHA (Social Health Authority)", hc_draft)
        self.assertNotIn("NHIF", hc_draft)

    def test_six_statutory_and_formatting_refinements(self):
        """Verifies Sec 25 formatting, conditional DPO phrasing, law firm retention, and M-Pesa spelling."""
        from services.rag_auditor import generate_static_policy_draft, detect_operational_sector
        from services.llm_gateway import condense_head_tail

        # 1. Test Section 2 (Sec 25(a)) - (Sec 25(h)) formatting & conditional DPO in all static templates
        sectors = [
            ("Kabarak University", "kabarak.ac.ke"),
            ("Avenue Hospital", "avenuehealthcare.com"),
            ("Zenka Digital", "zenka.co.ke"),
            ("Jumia Kenya", "jumia.co.ke"),
            ("Corporate Consulting", "corpconsult.co.ke")
        ]
        for name, domain in sectors:
            draft = generate_static_policy_draft(name, domain)
            for char in "abcdefgh":
                self.assertIn(f"(Sec 25({char}))", draft, f"Missing (Sec 25({char})) in {name}")
                self.assertNotIn(f"(25 {char})", draft, f"Found loose (25 {char}) in {name}")
            self.assertIn("designated Data Protection Officer where applicable under Section 24", draft)
            self.assertNotIn("A Data Protection Officer is not mandatory", draft)
            self.assertIn("M-Pesa", draft)
            self.assertNotIn("M-Pay", draft)
            self.assertNotIn("mpay", draft)

        # 2. Test Law Firm / Advocates detection and retention nuance
        law_sec = detect_operational_sector(
            "Bowmans Coulson Harney LLP Advocates",
            "bowmanslaw.com",
            "Legal practice, litigation, conveyancing property records, advocates act."
        )
        self.assertTrue(law_sec.get("is_law_firm"))
        self.assertIn("Legal Practice", law_sec.get("sector_label", ""))

        law_draft = generate_static_policy_draft("Bowmans Advocates LLP", "bowmanslaw.com", sector_info=law_sec)
        self.assertIn("Advocates Act (Cap 16)", law_draft)
        self.assertIn("Limitation of Actions Act (Cap 22)", law_draft)
        self.assertIn("7 to 12 years", law_draft.lower())

        # 3. Test Head+Tail condensation preserving 3500 head and 1500 tail
        long_text = "HEAD_" + ("A" * 4000) + "_MIDDLE_" + ("B" * 4000) + "_TAIL_FREEDOM_HEIGHTS_MALL"
        condensed = condense_head_tail(long_text, head_chars=3500, tail_chars=1500)
        self.assertTrue(condensed.startswith("HEAD_"))
        self.assertTrue(condensed.endswith("_TAIL_FREEDOM_HEIGHTS_MALL"))
        self.assertIn("CONDENSED FOR TOKEN WINDOW", condensed)

    def test_no_gdpr_hallucinations_in_static_drafts_and_templates(self):
        """Verifies zero occurrences of SCCs, 30(1)(c) or EU terms in static drafts and privacy policy template."""
        from services.rag_auditor import generate_static_policy_draft
        sectors = [
            ("Kabarak University", "kabarak.ac.ke"),
            ("Avenue Hospital", "avenuehealthcare.com"),
            ("Zenka Digital", "zenka.co.ke"),
            ("Jumia Kenya", "jumia.co.ke"),
            ("Corporate Consulting", "corpconsult.co.ke")
        ]
        for name, domain in sectors:
            draft = generate_static_policy_draft(name, domain)
            self.assertNotIn("Standard Contractual Clauses", draft, f"Found SCCs in {name} draft")
            self.assertNotIn("SCCs", draft, f"Found SCCs in {name} draft")
            self.assertNotIn("30(1)(c)", draft, f"Found 30(1)(c) in {name} draft")
            self.assertNotIn("30(1)(d)", draft, f"Found 30(1)(d) in {name} draft")
            self.assertNotIn("30(1)(f)", draft, f"Found 30(1)(f) in {name} draft")
            self.assertNotIn("whichever is higher", draft, f"Found 'whichever is higher' in {name} draft")
            self.assertIn("Section 30(1)(b)(i)", draft, f"Expected Section 30(1)(b)(i) in {name} draft")

        # Check templates/privacy_policy.html
        with open("templates/privacy_policy.html", "r", encoding="utf-8") as f:
            pp_html = f.read()
            self.assertNotIn("Standard Contractual Clauses", pp_html)
            self.assertNotIn("SCCs", pp_html)
            self.assertNotIn("30(1)(c)", pp_html)
            self.assertIn("Section 30(1)(b)(i)", pp_html)
            self.assertIn("Section 30(1)(b)(ii)", pp_html)
            self.assertIn("Section 30(1)(b)(vii)", pp_html)

    def test_static_policy_drafts_contain_no_pipe_tables(self):
        """Verifies that static fallback redrafts across all sectors use bolded bullet lists instead of pipe tables."""
        from services.rag_auditor import generate_static_policy_draft
        sectors = [
            ("Kabarak University", "kabarak.ac.ke"),
            ("Avenue Hospital", "avenuehealthcare.com"),
            ("Zenka Digital", "zenka.co.ke"),
            ("Jumia Kenya", "jumia.co.ke"),
            ("Corporate Consulting", "corpconsult.co.ke")
        ]
        for name, domain in sectors:
            draft = generate_static_policy_draft(name, domain)
            self.assertNotIn("| :---", draft, f"Found pipe table divider in {name} draft")
            self.assertNotIn("|---", draft, f"Found pipe table divider in {name} draft")
            # Verify bolded bullet list exists in Section 4
            self.assertIn("### 4. Purposes and Lawful Bases", draft, f"Section 4 missing in {name} draft")
            self.assertIn("- **", draft, f"Expected bolded bullets in {name} draft")

    def test_strip_markdown_for_text_converts_legacy_tables(self):
        """Verifies strip_markdown_for_text converts legacy pipe tables to clean bullet lines."""
        from services.rag_auditor import strip_markdown_for_text
        legacy_markdown = (
            "### 4. Purposes and Lawful Bases\n"
            "| Processing Activity | Lawful Basis |\n"
            "| :--- | :--- |\n"
            "| Order fulfillment | **Contractual Performance** |\n"
            "| Tax auditing | **Legal Obligation** |\n"
        )
        plain_text = strip_markdown_for_text(legacy_markdown)
        self.assertNotIn("|", plain_text)
        self.assertNotIn(":---", plain_text)
        self.assertIn("• Processing Activity: Lawful Basis", plain_text)
        self.assertIn("• Order fulfillment: Contractual Performance", plain_text)
        self.assertIn("• Tax auditing: Legal Obligation", plain_text)

    def test_generate_policy_pdf_with_legacy_table_and_markdown(self):
        """Verifies generate_policy_pdf processes legacy pipe tables and bold markdown without crashing."""
        from services.rag_auditor import generate_policy_pdf
        legacy_policy = (
            "# ODPC-COMPLIANT PRIVACY POLICY\n"
            "**Governed under the Kenya Data Protection Act, 2019**\n\n"
            "### 1. Introduction\n"
            "We are committed to protecting personal data.\n\n"
            "### 4. Purposes & Lawful Bases\n"
            "| Activity | Lawful Basis |\n"
            "| :--- | :--- |\n"
            "| Student admission | **Contractual Mandate** |\n"
            "| Exam registration | **Legal Obligation** |\n\n"
            "- **M-Pesa & Tax Records:** Retained for **7 years**.\n\n"
            "*Legal Disclaimer: AI-assisted readiness instrument.*"
        )
        pdf_bytes = generate_policy_pdf(legacy_policy, "Kabarak University", "test-audit-12345678")
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 1000)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        
        # Verify stamped statutory disclaimer is present in the PDF output
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(pdf_bytes))
        full_pdf_text = "".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("Advocates Act", full_pdf_text)
        self.assertIn("Kenya Data Protection Act, 2019", full_pdf_text)

    def test_html_table_preservation_in_clean_html_text(self):
        """Verifies HTML table rows with short cells are preserved as pipe-separated text."""
        from services.rag_auditor import clean_html_text
        html = """
        <html><body>
            <h2>6. Data Retention Schedules</h2>
            <table>
                <tr><th>Category</th><th>Period</th><th>Rationale</th></tr>
                <tr><td>Tax records</td><td>7 years</td><td>KRA obligation</td></tr>
                <tr><td>Audit logs</td><td>90 days</td><td>Download access</td></tr>
                <tr><td>Security logs</td><td>30 days</td><td>Abuse mitigation</td></tr>
                <tr><td>Analytics</td><td>Indefinitely</td><td>Anonymised macro trends</td></tr>
            </table>
        </body></html>
        """
        cleaned = clean_html_text(html)
        self.assertIn("7 years", cleaned)
        self.assertIn("90 days", cleaned)
        self.assertIn("30 days", cleaned)
        self.assertIn("Tax records | 7 years | KRA obligation", cleaned)

    def test_ignore_indefinitely_when_data_anonymised(self):
        """Verifies indefinitely is ignored when data is explicitly anonymised."""
        from services.rag_auditor import _audit_with_heuristics
        policy_text = """
        Privacy Notice of DataCorp Ltd.
        Contact: privacy@datacorp.co.ke, Nairobi, Kenya.
        We process customer account data. Retention periods:
        Tax records are kept for 7 years. Security logs are retained for 30 days.
        Aggregated, anonymised analytics are kept indefinitely as they contain no personal data.
        You may opt-out of marketing free of charge at any time. ODPC recourse at Britam Tower.
        """
        report = _audit_with_heuristics(policy_text, [], "DataCorp Ltd")
        retention_crit = next(c for c in report["core_criteria"] if c["key"] == "retention_schedule")
        self.assertEqual(retention_crit["status"], "PASS")
        self.assertEqual(retention_crit["score"], 10)
        retention_violation = next((v for v in report["violations"] if "retention" in v["title"].lower()), None)
        self.assertIsNone(retention_violation)

    @patch("services.rag_auditor.GEMINI_API_KEY", "test-gemini-key")
    @patch("services.rag_auditor.LLM_PROVIDER", "openai")
    @patch("services.rag_auditor.LLM_API_KEY", "test-groq-key")
    def test_smart_length_based_provider_routing(self):
        """Verifies documents > 9000 chars route to Gemini first, while shorter docs route to Groq first."""
        import services.rag_auditor as rag
        # Normal length doc (<= 9000 chars) -> Groq is first
        short_targets = rag.get_candidate_llm_targets(text_length=5000)
        self.assertEqual(short_targets[0]["provider"], "groq/openai")

        # Long multi-page doc (> 9000 chars) -> Gemini is prioritized FIRST due to 1M token context
        long_targets = rag.get_candidate_llm_targets(text_length=15000)
        self.assertEqual(long_targets[0]["provider"], "gemini")
        self.assertEqual(long_targets[0]["model"], "gemini-3.5-flash-lite")

    def test_clean_html_text_with_trafilatura(self):
        """Verifies clean_html_text strips nav/footer bloat and appends JSON-LD metadata."""
        from services.rag_auditor import clean_html_text
        sample_html = """
        <html>
        <head>
          <script type="application/ld+json">
          {"name": "Kenya Tech Ltd", "telephone": "+254700111222", "address": "Westlands, Nairobi"}
          </script>
        </head>
        <body>
          <nav><a href="/">Home</a> <a href="/cart">Cart (3)</a> <a href="/shop">Products</a></nav>
          <main>
            <h1>Privacy Notice</h1>
            <p>Kenya Tech Ltd processes customer personal data under the Kenya Data Protection Act 2019.</p>
            <p>We collect names, emails, and phone numbers to fulfill orders and communicate with users.</p>
            <p>Data subjects have rights under Section 26 to access, correct, or delete personal data.</p>
            <p>Complaints can be lodged with the ODPC at Britam Tower, Nairobi under Section 56.</p>
            <p>We implement strict encryption and security safeguards pursuant to Section 43.</p>
            <p>Data retention is limited to 7 years in compliance with statutory financial and tax obligations.</p>
          </main>
          <footer><p>Copyright 2026. All rights reserved.</p></footer>
        </body>
        </html>
        """
        extracted = clean_html_text(sample_html)
        self.assertNotIn("Cart (3)", extracted)
        self.assertIn("Kenya Tech Ltd", extracted)
        self.assertIn("Westlands, Nairobi", extracted)
        self.assertIn("Section 26", extracted)

    def test_bot_wall_guard_and_insufficient_content(self):
        """Verifies check_bot_wall_or_insufficient_content flags short text and anti-bot walls."""
        from services.rag_auditor import check_bot_wall_or_insufficient_content
        # Short text (< 350 chars)
        self.assertIsNotNone(check_bot_wall_or_insufficient_content("Short policy text."))
        # Bot wall challenges
        radware_html = "<html><body><h1>Verifying your browser</h1><p>Radware Bot Protection</p></body></html>"
        self.assertIsNotNone(check_bot_wall_or_insufficient_content("A" * 400, radware_html))
        cloudflare_text = "Enable JavaScript and cookies to continue. " + ("A" * 400)
        self.assertIsNotNone(check_bot_wall_or_insufficient_content(cloudflare_text))
        # Valid text
        valid_text = "Valid Privacy Policy text under Kenya Data Protection Act 2019. " * 15
        self.assertIsNone(check_bot_wall_or_insufficient_content(valid_text, "<html><body>...</body></html>"))

    @patch("services.rag_auditor.GEMINI_API_KEY", "")
    @patch("services.rag_auditor.LLM_API_KEY", "fake-key")
    @patch("openai.OpenAI")
    def test_audit_with_llm_chunk_and_token_capping(self, mock_openai_cls):
        """Verifies _audit_with_llm caps at top 8 legal chunks, uses Head+Tail smart sampling on Groq, max_tokens=3400, and reasoning_effort=medium."""
        from services.rag_auditor import _audit_with_llm
        from unittest.mock import MagicMock

        # Create mock client and response
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content='{"overall_score": 85, "core_criteria": [], "violations": []}'))
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        # Create 17 fake chunks with distances
        chunks = [
            {"id": i, "act_title": "DPA 2019", "section_ref": f"Sec {i}", "citation": f"Citation {i}", "content": f"Content {i}", "distance": 0.05 * i}
            for i in range(1, 18)
        ]
        long_text = "HEAD_" + ("A" * 6000) + "_MIDDLE_" + ("Z" * 5000) + "_TAIL"  # > 11,000 chars

        _audit_with_llm(long_text, chunks, "Test Corp", "test.co.ke")

        self.assertTrue(mock_client.chat.completions.create.called)
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        self.assertEqual(call_kwargs["max_tokens"], 8192)
        self.assertEqual(call_kwargs["temperature"], 0.0)
        self.assertEqual(call_kwargs.get("reasoning_effort"), "medium")

        # Inspect the user prompt passed to the model
        messages = call_kwargs["messages"]
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        
        # Verify only 8 chunks were included
        citation_count = user_msg.count("--- Citation")
        self.assertEqual(citation_count, 8)

        # Verify Groq uses Head + Tail sampling preserving both HEAD and TAIL
        policy_section = user_msg.split("<policy_text>")[-1].split("</policy_text>")[0].strip()
        self.assertIn("HEAD_", policy_section)
        self.assertIn("_TAIL", policy_section)
        self.assertIn("MIDDLE SECTIONS CONDENSED", policy_section)

    @patch("services.rag_auditor.GEMINI_API_KEY", "test-gemini-key")
    @patch("services.rag_auditor.LLM_PROVIDER", "openai")
    @patch("services.rag_auditor.LLM_API_KEY", "fake-key")
    @patch("openai.OpenAI")
    def test_audit_with_llm_gemini_full_text(self, mock_openai_cls):
        """Verifies Gemini receives full text without slicing on long documents."""
        from services.rag_auditor import _audit_with_llm
        from unittest.mock import MagicMock

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content='{"overall_score": 95, "core_criteria": [], "violations": []}'))
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        # 15,000 char document
        full_text = ("Kabarak University Privacy Policy. " * 450).strip()
        self.assertTrue(len(full_text) > 9000)

        _audit_with_llm(full_text, [], "Kabarak University", "kabarak.ac.ke")

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        # Should call Gemini first with 8192 max_tokens and JSON mode
        self.assertEqual(call_kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call_kwargs["max_tokens"], 8192)
        self.assertEqual(call_kwargs["response_format"], {"type": "json_object"})
        user_msg = next(m["content"] for m in call_kwargs["messages"] if m["role"] == "user")
        policy_section = user_msg.split("<policy_text>")[-1].split("</policy_text>")[0].strip()
        # Capped cleanly at 11,500 chars without middle condensing on Gemini
        self.assertNotIn("MIDDLE SECTIONS CONDENSED", policy_section)
        self.assertEqual(len(policy_section), min(len(full_text), 11500))

    @patch("services.rag_auditor.GEMINI_API_KEY", "test-gemini-key")
    @patch("services.rag_auditor.LLM_PROVIDER", "openai")
    @patch("services.rag_auditor.LLM_API_KEY", "fake-key")
    @patch("openai.OpenAI")
    def test_gemini_503_immediate_failover_to_secondary_gemini_model_with_full_text(self, mock_openai_cls):
        """Verifies 503 on primary model fails over immediately to secondary 1M-context model with FULL text and zero sleep."""
        from services.rag_auditor import _audit_with_llm
        from unittest.mock import MagicMock

        mock_client = MagicMock()
        err_503 = Exception("Error code: 503 - High Demand")
        setattr(err_503, "status_code", 503)

        mock_success = MagicMock()
        mock_success.choices = [
            MagicMock(message=MagicMock(content='{"overall_score": 92, "core_criteria": [], "violations": []}'))
        ]

        # Call 1: gemini-3.5-flash-lite -> 503
        # Call 2: immediately gemini-3.5-flash -> SUCCESS (zero sleep delay!)
        mock_client.chat.completions.create.side_effect = [err_503, mock_success]
        mock_openai_cls.return_value = mock_client

        # 42,000 char document
        full_text = ("Kabarak University Detailed Privacy Policy Statement. " * 800).strip()
        self.assertTrue(len(full_text) > 40000)

        result = _audit_with_llm(full_text, [], "Kabarak University", "kabarak.ac.ke")

        self.assertEqual(result["overall_score"], 92)
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)

        # Call 1 was gemini-3.5-flash-lite
        call1_kwargs = mock_client.chat.completions.create.call_args_list[0][1]
        self.assertEqual(call1_kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call1_kwargs["max_tokens"], 8192)
        self.assertEqual(call1_kwargs["response_format"], {"type": "json_object"})

        # Call 2 immediately failed over across providers to Groq primary (openai/gpt-oss-120b)
        call2_kwargs = mock_client.chat.completions.create.call_args_list[1][1]
        self.assertEqual(call2_kwargs["model"], "openai/gpt-oss-120b")
        self.assertEqual(call2_kwargs["max_tokens"], 8192)
        self.assertEqual(call2_kwargs.get("reasoning_effort"), "medium")

    @patch("services.rag_auditor.LLM_API_KEY", "fake-key")
    @patch("openai.OpenAI")
    def test_no_duplicate_placeholder_when_section_29_present(self, mock_openai_cls):
        """Verifies placeholder note is merged into existing Section 29 / Controller Identity gap without creating a duplicate."""
        from services.rag_auditor import _audit_with_llm
        from unittest.mock import MagicMock

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="""{
                "overall_score": 70,
                "core_criteria": [{"key": "data_controller_identity", "status": "FAIL", "score": 0}],
                "violations": [
                    {
                        "id": 1,
                        "title": "Incomplete Data Controller Identity Disclosures",
                        "severity": "High",
                        "citation": "Kenya Data Protection Act, 2019, Section 29",
                        "explanation": "Controller physical address is omitted.",
                        "recommended_fix": "Provide registered office address."
                    }
                ]
            }"""))
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        text_with_brackets = "Privacy Notice [Insert Email Address] [Physical Address]. Contact us."
        report = _audit_with_llm(text_with_brackets, [], "Test Org")

        # Must have only 1 violation, not 2
        self.assertEqual(len(report["violations"]), 1)
        v = report["violations"][0]
        self.assertIn("Section 29", v["citation"])
        self.assertIn("placeholders", v["explanation"].lower())


class TestSectorProfilingAndDynamicRedraft(unittest.TestCase):
    """Test context-aware sector profiling and tailored non-bloated policy redrafting."""

    def test_education_sector_profiling_and_redraft(self):
        """Verifies high school detection and zero e-commerce/fintech junk in redraft."""
        from services.rag_auditor import detect_operational_sector, generate_static_policy_draft, _audit_with_heuristics

        text = (
            "Alliance Girls High School Privacy Notice. P.O. Box 123 Nairobi, Kenya. "
            "We collect student academic progress, learner admission records, KCSE registration, "
            "parent emergency phone numbers (0712345678), and school fee receipts via M-Pesa. "
            "Student personal data is processed pursuant to the Basic Education Act. "
            "Parental consent is obtained at admission for all minors under 18 pursuant to Section 33. "
            "Medical emergency records are kept by the school nurse under Section 44. "
            "Retention: academic certificates permanent, student files 7 years. "
            "72-hour breach notification to ODPC under Section 43. "
            "ODPC complaints can be sent to complaints@odpc.go.ke at Britam Tower, Nairobi. "
            "We uphold principles of data minimisation and accuracy under Section 25. "
            "Data subject rights of access, correction, erasure, portability, objection honored within 30 days."
        )
        sector_info = detect_operational_sector("Alliance Girls High School", "alliancegirls.sc.ke", text)
        self.assertEqual(sector_info["sector"], "education")
        self.assertTrue(sector_info["has_minors"])

        # Verify heuristic audit marks non-commercial direct marketing as N/A
        audit_res = _audit_with_heuristics(text, [], "Alliance Girls High School", "alliancegirls.sc.ke", sector_info)
        marketing_crit = [c for c in audit_res["core_criteria"] if c["key"] == "direct_marketing_opt_out"][0]
        self.assertEqual(marketing_crit["status"], "N/A")
        self.assertEqual(marketing_crit["score"], 10)
        self.assertGreaterEqual(audit_res["overall_score"], 90)

        # Verify static draft has education focus and zero retail/cart junk
        draft = generate_static_policy_draft("Alliance Girls High School", "alliancegirls.sc.ke", "privacy@alliancegirls.sc.ke", sector_info)
        self.assertIn("EDUCATION SECTOR", draft)
        self.assertIn("Learner & Student Academic Data", draft)
        self.assertNotIn("shopping cart", draft.lower())
        self.assertNotIn("dispatch rider", draft.lower())
        self.assertNotIn("credit scoring", draft.lower())

    def test_children_and_pediatric_sector_routing(self):
        """Verifies children, youth, and pediatric keyword routing to education/healthcare with has_minors=True."""
        from services.rag_auditor import detect_operational_sector, _audit_with_heuristics

        # 1. Watoto Child Care
        sec_watoto = detect_operational_sector("Watoto Child Care Center", "watotochild.org")
        self.assertEqual(sec_watoto["sector"], "education")
        self.assertTrue(sec_watoto["has_minors"])

        # 2. Youth Hub
        sec_youth = detect_operational_sector("Kenya Youth Empowerment Network", "youthkenya.org")
        self.assertEqual(sec_youth["sector"], "education")
        self.assertTrue(sec_youth["has_minors"])

        # 3. Pediatric Clinic
        sec_pediatric = detect_operational_sector("Little Angels Pediatric Clinic", "angelsclinic.co.ke")
        self.assertEqual(sec_pediatric["sector"], "healthcare")
        self.assertTrue(sec_pediatric["has_minors"])

        # 4. Heuristic audit fails Section 33 when child organization lacks verifiable parental consent
        policy_without_consent = (
            "Watoto Child Care Center privacy policy. P.O. Box 45000 Nairobi. "
            "We provide daycare and early education services. Contact us at info@watotochild.org."
        )
        audit_res = _audit_with_heuristics(policy_without_consent, [], "Watoto Child Care Center", "watotochild.org", sec_watoto)
        crit_child = [c for c in audit_res["core_criteria"] if c["key"] == "children_data_protection"][0]
        self.assertEqual(crit_child["status"], "FAIL")
        self.assertEqual(crit_child["score"], 0)
        self.assertTrue(any("Parental Consent" in v["title"] or "Children" in v["title"] for v in audit_res["violations"]))

    def test_healthcare_sector_profiling_and_redraft(self):
        """Verifies clinic/hospital detection and Section 44 medical confidentiality in redraft."""
        from services.rag_auditor import detect_operational_sector, generate_static_policy_draft

        text = (
            "AAR Health Clinic Nairobi. We collect patient demographics, next-of-kin, medical history, "
            "clinical consultation records, laboratory diagnostic results, prescriptions, and SHA / insurance "
            "billing details under Section 44 of the Kenya Data Protection Act 2019 for healthcare care. "
            "Confidential patient records are retained for 10 years pursuant to Ministry of Health guidelines. "
            "We do not sell patient data for commercial marketing. Section 43 breach notifications are made within 72 hours. "
            "Contact ODPC at Britam Tower, Nairobi."
        )
        sector_info = detect_operational_sector("AAR Health Clinic Nairobi", "aarhealthcare.com", text)
        self.assertEqual(sector_info["sector"], "healthcare")
        self.assertTrue(sector_info["has_health_data"])

        draft = generate_static_policy_draft("AAR Health Clinic Nairobi", "aarhealthcare.com", "privacy@aarhealthcare.com", sector_info)
        self.assertIn("HEALTHCARE SECTOR", draft)
        self.assertIn("Sensitive Health Data", draft)
        self.assertIn("Section 44(1)(f)", draft)
        self.assertNotIn("shopping cart", draft.lower())
        self.assertNotIn("courier", draft.lower())
        self.assertNotIn("credit appraisal", draft.lower())

    def test_equity_afya_healthcare_priority_and_newline_sanitization(self):
        """Verifies newline sanitization in entity names and healthcare priority over parent brand 'Equity'."""
        from services.rag_auditor import extract_clean_entity_and_domain, detect_operational_sector

        # 1. Newline stripping from entity extraction
        raw_with_newlines = "Equity Afya \nLimited"
        clean_name, domain = extract_clean_entity_and_domain(raw_with_newlines)
        self.assertEqual(clean_name, "Equity Afya Limited")
        self.assertNotIn("\n", clean_name)

        # 2. Healthcare priority over generic parent brand 'equity' (which would otherwise score fintech)
        sec_info = detect_operational_sector("Equity Afya Limited", "equityafya.co.ke", "Equity Afya outpatient medical centre")
        self.assertEqual(sec_info["sector"], "healthcare")
        self.assertTrue(sec_info["has_health_data"])
        self.assertIn("Healthcare", sec_info["sector_label"])

    def test_retail_sector_profiling_and_redraft(self):
        """Verifies retail/e-commerce detection and order/courier focus in redraft."""
        from services.rag_auditor import detect_operational_sector, generate_static_policy_draft

        text = (
            "PrimeTech Kenya Online Electronics Store. We collect customer names, delivery addresses, "
            "dispatch rider tracking, customer orders, M-Pesa payment confirmation codes, and shopping cart cookies. "
            "We seek prior consent for promotional newsletters with an unburdened 48-hour opt-out mechanism. "
            "Financial sales records are kept for 7 years for KRA tax purposes. We notify ODPC within 72 hours of security breaches. "
            "ODPC recourse at Britam Tower."
        )
        sector_info = detect_operational_sector("PrimeTech Kenya Online Store", "primetech.ke", text)
        self.assertEqual(sector_info["sector"], "retail")
        self.assertTrue(sector_info["has_ecommerce"])

        draft = generate_static_policy_draft("PrimeTech Kenya Online Store", "primetech.ke", "privacy@primetech.ke", sector_info)
        self.assertIn("RETAIL & E-COMMERCE", draft)
        self.assertIn("Customer Account & Contact Details", draft)
        self.assertNotIn("patient", draft.lower())
        self.assertNotIn("learner", draft.lower())


class TestFlaskRoutes(unittest.TestCase):
    """Test web application routes and endpoints."""

    def setUp(self):
        flask_app_module.app.config["TESTING"] = True
        flask_app_module.app.config["SECRET_KEY"] = "test-secret-key"
        self.client = flask_app_module.app.test_client()

    def test_landing_page(self):
        """Verifies GET / returns 200 with ODPC branding and form tabs."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("SeraGuard", content)
        self.assertIn("Kenya Data Protection Act, 2019", content)
        self.assertIn("Scan URL", content)
        self.assertIn("Upload File", content)
        self.assertIn("Paste Text", content)

    def test_health_endpoint(self):
        """Verifies GET /health returns JSON."""
        response = self.client.get("/health")
        # May be 200 or 503 depending on database connection
        self.assertIn(response.status_code, [200, 503])
        data = response.get_json()
        self.assertEqual(data["service"], "SeraGuard - Kenyan ODPC Compliance Auditor SaaS")

    @patch("app.fetch_audit_report")
    def test_view_report_renders_without_undefined_error(self, mock_fetch):
        """Verifies GET /report/<id> renders 200 without Jinja2 UndefinedError for full_report."""
        mock_fetch.return_value = {
            "id": "mock-uuid-test",
            "target_url_or_name": "Test Organization",
            "risk_level": "Medium",
            "is_paid": False,
            "mpesa_receipt_number": None,
            "teaser_summary": {"entity_name": "Test Organization"},
            "full_report": {
                "entity_name": "Test Organization",
                "overall_score": 75,
                "executive_summary": "Test summary",
                "violations": [
                    {
                        "id": 1,
                        "title": "Missing DPO Contact",
                        "severity": "High",
                        "citation": "Section 24",
                        "explanation": "No contact details.",
                        "recommended_fix": "Appoint DPO"
                    }
                ]
            },
            "compliant_rewrite": ""
        }
        response = self.client.get("/report/mock-uuid-test")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8")
        self.assertIn("Test Organization", content)

    @patch("services.rag_auditor.GEMINI_API_KEY", "test-gemini-key")
    @patch("services.rag_auditor.LLM_API_KEY", "test-groq-key")
    @patch("services.rag_auditor.LLM_PROVIDER", "openai")
    def test_llm_gateway_timeout_failover(self, *mocks):
        """Verifies LLMGateway catches APITimeoutError and fails over to subsequent candidates."""
        from services.llm_gateway import LLMGateway
        from openai import APITimeoutError
        gateway = LLMGateway(groq_api_key="test-groq", gemini_api_key="test-gemini")

        call_count = 0
        def mock_create(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First model times out
                raise APITimeoutError("Request timed out after 15.0s")
            # Fallback model succeeds
            mock_choice = MagicMock()
            mock_choice.message.content = json.dumps({"overall_score": 80, "violations": []})
            mock_resp = MagicMock()
            mock_resp.choices = [mock_choice]
            return mock_resp

        with patch("openai.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_openai_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = mock_create

            long_doc = "A" * 10000
            result, model = gateway.generate_json("System prompt", "User prompt", document_text=long_doc)
            self.assertEqual(result["overall_score"], 80)
            self.assertEqual(model, "openai/gpt-oss-120b")
            self.assertGreaterEqual(call_count, 2)
            # Call 1 was primary Gemini (35s), Call 2 immediately failed over to Groq (15s)
            call1_kwargs = mock_openai_cls.call_args_list[0][1]
            call2_kwargs = mock_openai_cls.call_args_list[1][1]
            self.assertEqual(call1_kwargs.get("timeout"), 35.0)
            self.assertEqual(call2_kwargs.get("timeout"), 15.0)
            self.assertEqual(call2_kwargs.get("max_retries"), 0)

    def test_payment_endpoint_clickwrap_validation(self):
        """Ensures payment initiation strictly rejects requests without accepted_terms."""
        from app import app
        with app.test_client() as client:
            with patch("app.fetch_audit_report") as mock_fetch:
                mock_fetch.return_value = {
                    "id": "11111111-2222-3333-4444-555555555555",
                    "is_paid": False
                }
                # 1. Missing accepted_terms
                resp1 = client.post(
                    "/api/pay/stk-push/11111111-2222-3333-4444-555555555555",
                    json={"phone_number": "0712345678"}
                )
                self.assertEqual(resp1.status_code, 400)
                data1 = resp1.get_json()
                self.assertFalse(data1["success"])
                self.assertIn("Terms of Service", data1["error"])

                # 2. accepted_terms is False
                resp2 = client.post(
                    "/api/pay/11111111-2222-3333-4444-555555555555",
                    json={"phone_number": "0712345678", "accepted_terms": False}
                )
                self.assertEqual(resp2.status_code, 400)

                # 3. accepted_terms is True proceeds to Daraja call
                with patch("app.initiate_stk_push") as mock_stk, \
                     patch("app.get_db_connection") as mock_db:
                    mock_stk.return_value = {
                        "success": True,
                        "checkout_request_id": "ws_CO_12345",
                        "customer_message": "Success"
                    }
                    mock_conn = MagicMock()
                    mock_db.return_value.__enter__.return_value = mock_conn
                    resp3 = client.post(
                        "/api/pay/stk-push/11111111-2222-3333-4444-555555555555",
                        json={"phone_number": "0712345678", "accepted_terms": True}
                    )
                    self.assertEqual(resp3.status_code, 200)
                    data3 = resp3.get_json()
                    self.assertTrue(data3["success"])
                    self.assertEqual(data3["checkout_id"], "ws_CO_12345")

    def test_favicon_route(self):
        """Verifies /favicon.ico serves the SVG favicon with 200 OK and proper mimetype."""
        from app import app
        with app.test_client() as client:
            resp = client.get("/favicon.ico")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("image/svg+xml", resp.content_type)
            self.assertIn(b"<svg", resp.data)

    def test_generic_legal_heading_never_overrides_brand_name(self):
        """Verifies generic headings like 'Legal' or 'Terms, Privacy & Data Protection' never override brand names."""
        from bs4 import BeautifulSoup
        from services.rag_auditor import _extract_brand_title, extract_clean_entity_and_domain

        # 1. Multi-segment title starting with 'Legal' and compound policy heading
        soup_legal = BeautifulSoup(
            "<html><head><title>Legal — Terms, Privacy &amp; Data Protection | SOKONI MARKETPLACE</title></head></html>",
            "html.parser"
        )
        self.assertEqual(_extract_brand_title(soup_legal), "SOKONI MARKETPLACE")

        # 2. Subpage with generic heading preserves homepage brand fallback
        soup_sub = BeautifulSoup("<html><head><title>Legal</title></head></html>", "html.parser")
        self.assertEqual(_extract_brand_title(soup_sub, fallback="SOKONI MARKETPLACE"), "SOKONI MARKETPLACE")
        self.assertEqual(_extract_brand_title(soup_sub), "")

        # 3. Real brand containing 'Legal' is preserved
        soup_firm = BeautifulSoup(
            "<html><head><title>Privacy Policy | Bowmans Legal</title></head></html>",
            "html.parser"
        )
        self.assertEqual(_extract_brand_title(soup_firm), "Bowmans Legal")

        # 4. extract_clean_entity_and_domain ignores 'Legal' and falls back to policy text / domain
        entity, domain = extract_clean_entity_and_domain(
            "Legal | https://mysokoni.co.ke/legal#privacy",
            "SOKONI is operated by Bravilex International Co. Limited in Kenya."
        )
        self.assertNotEqual(entity.lower(), "legal")
        self.assertEqual(domain, "mysokoni.co.ke")
        self.assertIn("Bravilex", entity)

        # 5. Without body text, falls back to clean domain brand rather than 'Legal'
        entity2, domain2 = extract_clean_entity_and_domain("Legal | https://mysokoni.co.ke/legal#privacy", "")
        self.assertNotEqual(entity2.lower(), "legal")
        self.assertEqual(domain2, "mysokoni.co.ke")
        self.assertIn("Mysokoni", entity2)

    def test_crawler_discovers_data_privacy_statement_paths(self):
        """Verifies URL crawler probes /data-privacy-statement and /data-privacy-statements."""
        from services.rag_auditor import scrape_policy_from_url

        policy_body = (
            "<html><head><title>Data Privacy Statement | Safaricom PLC</title></head>"
            "<body><h1>Data Privacy Statement</h1>"
            "<p>Safaricom PLC processes personal data in strict compliance with the Kenya Data Protection Act, 2019 "
            "and the Data Protection (General) Regulations, 2021. We collect subscriber identity, mobile network usage, "
            "and billing records to provide telecommunications and mobile money services. We retain financial and tax "
            "records for seven years as required under Kenyan law and report data breaches to the ODPC within 72 hours. "
            "Data subjects may exercise rights of access, rectification, erasure, portability, and objection by contacting "
            "our Data Protection Officer at dpo@safaricom.co.ke or lodging complaints with the ODPC at Britam Tower.</p>"
            "</body></html>"
        )
        homepage_html = "<html><head><title>Safaricom PLC - Home</title></head><body><h1>Welcome</h1></body></html>"

        for target_path in ("/data-privacy-statement", "/data-privacy-statements"):
            def fake_get(url, **kwargs):
                resp = MagicMock()
                resp.encoding = "utf-8"
                resp.url = url
                if url.rstrip("/") == "https://exampletelco.co.ke":
                    resp.status_code = 200
                    resp.text = homepage_html
                elif url.endswith(target_path):
                    resp.status_code = 200
                    resp.text = policy_body
                else:
                    resp.status_code = 404
                    resp.text = "Not Found"
                return resp

            with patch("services.rag_auditor.is_safe_public_url", return_value=True), \
                 patch("services.rag_auditor.requests.Session.get", side_effect=fake_get):
                result = scrape_policy_from_url("https://exampletelco.co.ke")
                self.assertTrue(result["source_url"].endswith(target_path))
                self.assertEqual(result["title"], "Safaricom PLC")
                self.assertIn("Data Protection Act", result["text"])

    def test_seo_routes_metadata_and_noindex_protection(self):
        """Verifies /robots.txt, /sitemap.xml, Open Graph tags, JSON-LD schema, and report noindex headers."""
        import json
        import re
        import xml.etree.ElementTree as ET
        from app import app

        with app.test_client() as client:
            # 1. robots.txt
            robots_resp = client.get("/robots.txt")
            self.assertEqual(robots_resp.status_code, 200)
            self.assertIn("text/plain", robots_resp.content_type)
            robots_txt = robots_resp.get_data(as_text=True)
            self.assertIn("Disallow: /report/", robots_txt)
            self.assertIn("Disallow: /download/", robots_txt)
            self.assertIn("Disallow: /api/", robots_txt)
            self.assertIn("Sitemap: https://seraguard.co.ke/sitemap.xml", robots_txt)

            # 2. sitemap.xml includes all 7 public pages with accurate priorities
            sitemap_resp = client.get("/sitemap.xml")
            self.assertEqual(sitemap_resp.status_code, 200)
            self.assertIn("xml", sitemap_resp.content_type)
            sitemap_xml = sitemap_resp.get_data(as_text=True)
            root = ET.fromstring(sitemap_xml)
            url_map = {}
            for url_el in root:
                loc = next((c.text for c in url_el if c.tag.endswith("loc")), None)
                prio = next((c.text for c in url_el if c.tag.endswith("priority")), None)
                if loc:
                    url_map[loc] = prio

            expected_guides = [
                "/odpc-compliance-checklist",
                "/privacy-policy-generator-kenya",
                "/odpc-fines-and-penalties",
                "/dpo-requirements-kenya",
            ]
            self.assertEqual(url_map.get("https://seraguard.co.ke/"), "1.0")
            for guide_path in expected_guides:
                self.assertEqual(url_map.get(f"https://seraguard.co.ke{guide_path}"), "0.9")
            self.assertEqual(url_map.get("https://seraguard.co.ke/privacy-policy"), "0.3")
            self.assertEqual(url_map.get("https://seraguard.co.ke/terms"), "0.3")
            self.assertFalse(any("/report/" in loc for loc in url_map))

            # 2b. Verify all 4 SEO guide routes return 200 with canonical link & valid JSON-LD
            for guide_path in expected_guides:
                g_resp = client.get(guide_path)
                self.assertEqual(g_resp.status_code, 200, f"Guide {guide_path} failed to render")
                g_html = g_resp.get_data(as_text=True)
                self.assertIn(f'<link rel="canonical" href="https://seraguard.co.ke{guide_path}">', g_html)
                g_ld = re.search(r'<script type="application/ld\+json">(.*?)</script>', g_html, re.S)
                self.assertIsNotNone(g_ld, f"Missing JSON-LD on {guide_path}")
                json.loads(g_ld.group(1))

            # 3. Homepage meta, OG tags, OG image asset, and valid JSON-LD
            home_resp = client.get("/")
            self.assertEqual(home_resp.status_code, 200)
            html = home_resp.get_data(as_text=True)
            self.assertIn('<link rel="canonical" href="https://seraguard.co.ke/">', html)
            self.assertIn('<meta name="description"', html)
            self.assertIn('property="og:image" content="https://seraguard.co.ke/static/og-image.png"', html)
            self.assertIn('name="twitter:card" content="summary_large_image"', html)
            self.assertIn('id="odpc-faq"', html)

            ld_match = re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S)
            self.assertIsNotNone(ld_match)
            ld_data = json.loads(ld_match.group(1))
            graph_types = {node["@type"] for node in ld_data["@graph"]}
            self.assertEqual(graph_types, {"Organization", "SoftwareApplication", "FAQPage"})

            # 4. Static OG image exists and serves cleanly
            og_resp = client.get("/static/og-image.png")
            self.assertEqual(og_resp.status_code, 200)
            self.assertIn("image/png", og_resp.content_type)

            # 5. Private report route sends X-Robots-Tag: noindex, nofollow
            with patch("app.fetch_audit_report", return_value=None):
                rep_resp = client.get("/report/11111111-2222-3333-4444-555555555555")
                self.assertEqual(rep_resp.headers.get("X-Robots-Tag"), "noindex, nofollow")

    def test_resend_payment_receipt_and_nonblocking_callback(self):
        """Verifies Resend receipt formatting/attachment, email validation, and daemon thread dispatch on M-Pesa callback."""
        import base64
        from app import app
        from services.email_service import send_payment_receipt

        # 1. Missing RESEND_API_KEY skips gracefully without raising
        with patch.dict(os.environ, {"RESEND_API_KEY": ""}, clear=False):
            ok = send_payment_receipt(
                to_email="founder@acme.co.ke",
                entity_name="Acme Kenya Ltd",
                audit_id="11111111-2222-3333-4444-555555555555",
                mpesa_receipt="SHG12345AA",
                amount_kes=2000,
                report_url="https://seraguard.co.ke/report/11111111-2222-3333-4444-555555555555",
                pdf_bytes=b"%PDF-1.4 fake",
            )
            self.assertFalse(ok)

        # 2. Valid RESEND_API_KEY sends HTML receipt + PDF attachment
        with patch.dict(os.environ, {"RESEND_API_KEY": "re_test_key"}, clear=False), \
             patch("services.email_service.resend.Emails.send", return_value={"id": "email_123"}) as mock_send:
            ok = send_payment_receipt(
                to_email="founder@acme.co.ke",
                entity_name="Acme & Co Ltd",
                audit_id="11111111-2222-3333-4444-555555555555",
                mpesa_receipt="SHG12345AA",
                amount_kes=2000,
                report_url="https://seraguard.co.ke/report/11111111-2222-3333-4444-555555555555",
                pdf_bytes=b"%PDF-1.4 sample-policy",
            )
            self.assertTrue(ok)
            mock_send.assert_called_once()
            payload = mock_send.call_args[0][0]
            self.assertEqual(payload["from"], "SeraGuard <support@seraguard.co.ke>")
            self.assertEqual(payload["to"], ["founder@acme.co.ke"])
            self.assertIn("KES 2,000", payload["html"])
            self.assertIn("SHG12345AA", payload["html"])
            self.assertIn("Acme &amp; Co Ltd", payload["html"])
            self.assertIn("https://seraguard.co.ke/report/11111111-2222-3333-4444-555555555555", payload["html"])
            self.assertEqual(len(payload["attachments"]), 1)
            self.assertEqual(payload["attachments"][0]["filename"], "SeraGuard_ODPC_Policy.pdf")
            self.assertEqual(
                base64.b64decode(payload["attachments"][0]["content"]),
                b"%PDF-1.4 sample-policy"
            )

        with app.test_client() as client:
            # 3. Invalid customer_email is rejected with 400
            with patch("app.fetch_audit_report", return_value={"id": "11111111-2222-3333-4444-555555555555", "is_paid": False}):
                bad_resp = client.post(
                    "/api/pay/stk-push/11111111-2222-3333-4444-555555555555",
                    json={"phone_number": "0712345678", "customer_email": "not-an-email", "accepted_terms": True}
                )
                self.assertEqual(bad_resp.status_code, 400)

            # 4. M-Pesa callback marks PAID, spawns daemon thread, and immediately returns 200 OK
            mock_conn = MagicMock()
            mock_cur = MagicMock()
            mock_cur.fetchone.return_value = {"id": "11111111-2222-3333-4444-555555555555"}
            mock_conn.cursor.return_value.__enter__.return_value = mock_cur

            callback_body = {
                "Body": {
                    "stkCallback": {
                        "MerchantRequestID": "12345",
                        "CheckoutRequestID": "ws_CO_99999",
                        "ResultCode": 0,
                        "ResultDesc": "The service request is processed successfully.",
                        "CallbackMetadata": {
                            "Item": [
                                {"Name": "Amount", "Value": 2000},
                                {"Name": "MpesaReceiptNumber", "Value": "SHG99999ZZ"},
                                {"Name": "PhoneNumber", "Value": 254712345678}
                            ]
                        }
                    }
                }
            }

            mock_threading = MagicMock()
            with patch.dict(os.environ, {"MPESA_CALLBACK_SECRET": ""}, clear=False), \
                 patch("app.get_db_connection") as mock_db, \
                 patch("app.threading", mock_threading):
                mock_db.return_value.__enter__.return_value = mock_conn
                cb_resp = client.post("/api/mpesa/callback", json=callback_body)
                self.assertEqual(cb_resp.status_code, 200)
                self.assertEqual(cb_resp.get_json()["ResultCode"], 0)
                mock_threading.Thread.assert_called_once()
                _, t_kwargs = mock_threading.Thread.call_args
                self.assertTrue(t_kwargs.get("daemon"))
                self.assertEqual(
                    t_kwargs.get("args"),
                    ("11111111-2222-3333-4444-555555555555", "SHG99999ZZ", 2000)
                )
                mock_threading.Thread.return_value.start.assert_called_once()

    def test_missing_or_empty_privacy_url_falls_back_to_homepage_baseline(self):
        """Verifies 404 or <120-char /privacy URLs fall back to root homepage and generate a 0/100 Missing Privacy Notice audit."""
        from services.rag_auditor import scrape_policy_from_url, build_missing_policy_audit

        homepage_html = (
            "<html><head><title>Nairobi Fresh Mart | Online Grocery Delivery</title></head>"
            "<body><h1>Nairobi Fresh Mart</h1>"
            "<p>Order fresh groceries online with same-day courier delivery across Nairobi and instant M-Pesa checkout. "
            "Add products to your shopping cart and track your dispatch rider.</p></body></html>"
        )
        blank_privacy_html = "<html><head><title>Privacy Policy</title></head><body><p>Coming soon.</p></body></html>"

        # Case A: Root URL with no privacy link and all probe paths returning 404
        def fake_get_404(url, **kwargs):
            resp = MagicMock()
            resp.encoding = "utf-8"
            resp.url = url
            if url.rstrip("/") == "https://nairobifresh.co.ke":
                resp.status_code = 200
                resp.text = homepage_html
            else:
                resp.status_code = 404
                resp.text = "Not Found"
                resp.raise_for_status.side_effect = Exception("404")
            return resp

        with patch("services.rag_auditor.is_safe_public_url", return_value=True), \
             patch("services.rag_auditor.requests.Session.get", side_effect=fake_get_404):
            res_root = scrape_policy_from_url("https://nairobifresh.co.ke")
            self.assertTrue(res_root["is_missing_policy"])
            self.assertEqual(res_root["title"], "Nairobi Fresh Mart")
            self.assertIn("shopping cart", res_root["text"].lower())

            # Case B: Direct /privacy URL returning 404 falls back to root homepage
            res_direct_404 = scrape_policy_from_url("https://nairobifresh.co.ke/privacy")
            self.assertTrue(res_direct_404["is_missing_policy"])
            self.assertEqual(res_direct_404["title"], "Nairobi Fresh Mart")

        # Case C: Direct /privacy URL returning HTTP 200 with <120 chars falls back to root homepage
        def fake_get_blank(url, **kwargs):
            resp = MagicMock()
            resp.encoding = "utf-8"
            resp.url = url
            resp.status_code = 200
            if url.rstrip("/").endswith("/privacy"):
                resp.text = blank_privacy_html
            else:
                resp.text = homepage_html
            return resp

        with patch("services.rag_auditor.is_safe_public_url", return_value=True), \
             patch("services.rag_auditor.requests.Session.get", side_effect=fake_get_blank):
            res_blank = scrape_policy_from_url("https://nairobifresh.co.ke/privacy")
            self.assertTrue(res_blank["is_missing_policy"])
            self.assertEqual(res_blank["title"], "Nairobi Fresh Mart")

        # Verify build_missing_policy_audit builds a 0/100 High/Critical risk report flagging Sec 25 & 29
        audit = build_missing_policy_audit(res_root["text"], "Nairobi Fresh Mart | https://nairobifresh.co.ke")
        self.assertEqual(audit["risk_level"], "High")
        self.assertEqual(audit["full_report"]["overall_score"], 0)
        self.assertEqual(audit["full_report"]["sector"], "retail")
        self.assertTrue(audit["full_report"]["requires_redraft"])
        self.assertIn("Sections 25 & 29", audit["full_report"]["violations"][0]["title"])

    def test_generate_new_policy_from_scratch_tab_and_route(self):
        """Verifies the 4th 'Generate New Policy' tab renders and creates a 0/100 baseline report ready for M-Pesa unlock."""
        from app import app

        with app.test_client() as client:
            # 1. Homepage includes the 4th tab and all 3 inputs
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            html = home.get_data(as_text=True)
            self.assertIn('id="tab-scratch-btn"', html)
            self.assertIn("Generate New Policy", html)
            self.assertIn('name="scratch_entity_name"', html)
            self.assertIn('name="scratch_location_url"', html)
            self.assertIn('name="scratch_data_collected"', html)

            # 2. Missing organization name returns 400
            err_resp = client.post("/api/audit", json={"scan_type": "scratch", "scratch_entity_name": ""})
            self.assertEqual(err_resp.status_code, 400)

            # 3. Valid Generate New Policy submission creates 0/100 report with baseline summary
            captured = {}

            def fake_save(target_url_or_name, raw_input_text, audit_result):
                captured["target"] = target_url_or_name
                captured["raw_text"] = raw_input_text
                captured["audit"] = audit_result
                return "22222222-3333-4444-5555-666666666666"

            with patch("app.find_recent_cached_audit", return_value=None), \
                 patch("app.save_audit_report", side_effect=fake_save):
                ok_resp = client.post(
                    "/api/audit",
                    json={
                        "scan_type": "scratch",
                        "scratch_entity_name": "Savannah Fresh Logistics Ltd",
                        "scratch_location_url": "https://savannahfresh.co.ke — Westlands, Nairobi",
                        "scratch_data_collected": "Customer names, phone numbers, delivery addresses, and M-Pesa payments",
                    }
                )
                self.assertEqual(ok_resp.status_code, 200)
                body = ok_resp.get_json()
                self.assertTrue(body["success"])
                self.assertEqual(body["audit_id"], "22222222-3333-4444-5555-666666666666")
                self.assertEqual(captured["audit"]["full_report"]["overall_score"], 0)
                self.assertEqual(captured["audit"]["full_report"]["entity_name"], "Savannah Fresh Logistics Ltd")
                self.assertIn("No existing privacy notice published", captured["audit"]["full_report"]["executive_summary"])
                self.assertTrue(captured["audit"]["full_report"]["requires_redraft"])

    @patch("services.rag_auditor.get_candidate_llm_targets", return_value=[{"model": "mock-model"}])
    @patch("services.rag_auditor.LLM_PROVIDER", "openai")
    def test_generate_compliant_policy_narrative_prose_and_unicode_mpesa_sanitization(self, _mock_targets):
        """Verifies narrative prose drafting instructions and Unicode non-breaking hyphen M‑Pay -> M-Pesa sanitization."""
        from services.rag_auditor import generate_compliant_policy_with_llm

        captured_prompts = {}
        mock_gw = MagicMock()

        def fake_generate_text(system_prompt, user_content, max_output_tokens=3600, document_text=""):
            captured_prompts["system"] = system_prompt
            captured_prompts["max_tokens"] = max_output_tokens
            # Simulate model returning Unicode non-breaking hyphen M‑Pay, mpay, and natural Section 25 prose
            draft = (
                "# Privacy Policy — Savannah Fresh Ltd\n\n"
                "### 1. Controller Identity & Scope\n"
                "1.1 Savannah Fresh Ltd processes payments via M\u2011Pay and mpay alongside bank transfers. "
                "We process your personal data lawfully, fairly, and in a transparent manner in accordance with "
                "Section 25(b) of the Data Protection Act, 2019, and also correct malformed (25 a) references. "
                + ("Additional compliant narrative clause explaining data subject rights under Kenyan law. " * 6)
            )
            return draft, "mock-model"

        mock_gw.generate_text.side_effect = fake_generate_text

        with patch("services.rag_auditor.get_llm_gateway", return_value=mock_gw):
            result = generate_compliant_policy_with_llm(
                document_text="Savannah Fresh Ltd operates in Nairobi, Kenya.",
                entity_name="Savannah Fresh Ltd",
                domain="savannahfresh.co.ke",
                violations=[{"severity": "High", "title": "Missing Sec 25", "citation": "DPA 2019", "recommended_fix": "Add Sec 25"}],
                legal_chunks=[],
                fallback_draft="fallback",
            )

        self.assertIn("NARRATIVE PROSE OVER BARE BULLETS", captured_prompts["system"])
        self.assertEqual(captured_prompts["max_tokens"], 3600)
        self.assertNotIn("M\u2011Pay", result)
        self.assertNotIn("mpay", result.lower())
        self.assertIn("M-Pesa", result)
        self.assertIn("Section 25(b) of the Data Protection Act, 2019", result)
        self.assertIn("(Section 25(a))", result)

    def test_unicode_non_breaking_hyphens_stripped_before_text_and_pdf_rendering(self):
        """Verifies \\u2011 and \\u2010 are normalized to ASCII '-' across text sanitizer, ReportLab inline formatter, and PDF output."""
        import io
        from pypdf import PdfReader
        from services.rag_auditor import (
            strip_markdown_for_text,
            format_inline_markdown_for_reportlab,
            generate_policy_pdf,
        )

        raw = "### 1. Privacy\u2011Compliance & next\u2010of\u2011kin Details\nWe safeguard next\u2011of\u2011kin and opt\u2010out records."
        clean_txt = strip_markdown_for_text(raw)
        self.assertNotIn("\u2011", clean_txt)
        self.assertNotIn("\u2010", clean_txt)
        self.assertIn("Privacy-Compliance", clean_txt)
        self.assertIn("next-of-kin", clean_txt)
        self.assertIn("opt-out", clean_txt)

        rl_fmt = format_inline_markdown_for_reportlab("**Privacy\u2011Compliance** and next\u2010of\u2011kin")
        self.assertNotIn("\u2011", rl_fmt)
        self.assertNotIn("\u2010", rl_fmt)
        self.assertIn("<b>Privacy-Compliance</b>", rl_fmt)

        pdf_bytes = generate_policy_pdf(raw, "Next\u2011Gen Health\u2010Care Ltd", "11111111-2222-3333-4444-555555555555")
        reader = PdfReader(io.BytesIO(pdf_bytes))
        extracted = "\n".join((p.extract_text() or "") for p in reader.pages)
        self.assertNotIn("\u2011", extracted)
        self.assertNotIn("\u2010", extracted)
        self.assertIn("Privacy-Compliance", extracted)
        self.assertIn("next-of-kin", extracted)
        self.assertIn("Next-Gen Health-Care Ltd", extracted)

    def test_document_readiness_scope_badge_in_report_html_and_pdf_page_1(self):
        """Verifies the compact Document Readiness & Scope Badge renders above Section 1 in HTML and on Page 1 of the PDF."""
        import io
        from pathlib import Path
        from pypdf import PdfReader
        from services.rag_auditor import generate_policy_pdf

        # 1. Verify HTML template placement & light wording
        report_html = Path("templates/report.html").read_text(encoding="utf-8")
        badge_idx = report_html.find('id="document-readiness-badge"')
        policy_idx = report_html.find('id="policy-content-rendered"')
        raw_idx = report_html.find('id="policy-content-raw"')
        self.assertGreater(badge_idx, -1)
        self.assertGreater(policy_idx, badge_idx)
        self.assertGreater(raw_idx, policy_idx)

        badge_snippet = report_html[badge_idx:policy_idx]
        self.assertIn("DOCUMENT READINESS DRAFT", badge_snippet)
        self.assertIn("KENYA DPA 2019 &amp; 2021 REGULATIONS ALIGNED", badge_snippet)
        self.assertIn("Scope of Assessment:", badge_snippet)
        self.assertIn("Adoption Action:", badge_snippet)
        self.assertIn("we recommend a quick review by an Advocate of", badge_snippet)
        self.assertNotIn("must", badge_snippet.lower())

        # 2. Verify PDF Page 1 contains BOTH the compact badge AND Section 1
        sample_policy = (
            "### 1. Introduction and Data Controller Identity\n"
            "1.1 Savannah Fresh Ltd is committed to safeguarding personal data in accordance with the Kenya Data Protection Act, 2019.\n\n"
            "### 2. Principles of Data Protection\n"
            "2.1 All personal data is processed lawfully, fairly, and transparently under Section 25 of the Act.\n"
        )
        pdf_bytes = generate_policy_pdf(sample_policy, "Savannah Fresh Ltd", "11111111-2222-3333-4444-555555555555")
        reader = PdfReader(io.BytesIO(pdf_bytes))
        page1_text = " ".join((reader.pages[0].extract_text() or "").split())

        self.assertIn("DOCUMENT READINESS DRAFT", page1_text)
        self.assertIn("KENYA DPA 2019 & 2021 REGULATIONS ALIGNED", page1_text)
        self.assertIn("Scope of Assessment:", page1_text)
        self.assertIn("Adoption Action:", page1_text)
        self.assertIn("we recommend a quick review by an Advocate of the High Court of Kenya", page1_text)
        self.assertIn("1. Introduction and Data Controller Identity", page1_text)
        self.assertLess(page1_text.find("DOCUMENT READINESS DRAFT"), page1_text.find("1. Introduction and Data Controller Identity"))

    def test_report_page_trust_and_conversion_refinements(self):
        """Verifies all 5 report UX/conversion refinements across unpaid & paid report renders."""
        from app import app

        base_report = {
            "id": "99999999-8888-7777-6666-555555555555",
            "target_url_or_name": "https://digisoft.co.ke/privacy",
            "risk_level": "High",
            "is_paid": False,
            "mpesa_receipt_number": None,
            "compliant_rewrite": "### 1. Introduction\nDigisoft Solutions complies with DPA 2019.",
            "full_report": {
                "entity_name": "Digisoft Solutions",
                "overall_score": 12,
                "projected_score": 96,
                "requires_redraft": True,
                "executive_summary": "Multiple statutory omissions detected under Kenya DPA 2019.",
                "violations": [
                    {
                        "id": 1,
                        "severity": "Critical",
                        "title": "Missing ODPC Complaint Channel",
                        "citation": "Kenya DPA 2019, Section 56",
                        "explanation": "Policy omits ODPC complaint details.",
                        "recommended_fix": "Add complaints@odpc.go.ke recourse.",
                    },
                    {
                        "id": 2,
                        "severity": "High",
                        "title": "Missing 72-Hour Breach Notification",
                        "citation": "Kenya DPA 2019, Section 43",
                        "explanation": "No 72-hour breach reporting clause.",
                        "recommended_fix": "Commit to 72-hour ODPC notification.",
                    },
                ],
            },
        }

        with app.test_client() as client:
            # 1. Unpaid preview state
            with patch("app.fetch_audit_report", return_value=base_report):
                resp = client.get("/report/99999999-8888-7777-6666-555555555555")
                self.assertEqual(resp.status_code, 200)
                html = resp.get_data(as_text=True)

                # (1) Readable emails protected from Cloudflare obfuscation
                self.assertNotIn("[email protected]", html.lower())
                self.assertIn("<!--email_off-->", html)
                self.assertIn('href="mailto:support@seraguard.co.ke"', html)
                self.assertIn('href="mailto:complaints@odpc.go.ke"', html)

                # (2) Technical embedding badge removed from header
                self.assertNotIn("BAAI/bge-small-en-v1.5 (384d)", html)

                # (3) STK Push waiting box is empty/hidden by default and stored in <template>
                self.assertIn('id="mpesa-checkout-card"', html)
                self.assertIn('<div id="mpesa-waiting-view" class="hidden text-center py-6" hidden style="display: none;"></div>', html)
                self.assertIn('<template id="mpesa-waiting-template">', html)
                self.assertIn("isValidSafaricomPhone", html)

                # (4) Personalized visible Clause 1 teaser includes entity name
                teaser_start = html.find('id="personalized-policy-teaser"')
                teaser_end = html.find("<!-- Blurred Clauses 2-11", teaser_start)
                self.assertGreater(teaser_start, -1)
                self.assertGreater(teaser_end, teaser_start)
                teaser_block = html[teaser_start:teaser_end]
                self.assertIn("Digisoft Solutions", teaser_block)
                self.assertNotIn("blur-locked-text", teaser_block)

                # (5) Sticky conversion bar shows Risk Score + smooth-scroll CTA
                sticky_start = html.find('id="sticky-conversion-bar"')
                self.assertGreater(sticky_start, -1)
                sticky_block = html[sticky_start:sticky_start + 1400]
                self.assertIn("High Risk: 12/100", sticky_block)
                self.assertIn("Unlock Full Report &amp; Policy", sticky_block)
                self.assertIn("scrollToMpesaCheckout()", sticky_block)

            # 2. Paid unlocked state hides paywall checkout card & sticky conversion bar
            paid_report = dict(base_report, is_paid=True, mpesa_receipt_number="SHG88888AA")
            with patch("app.fetch_audit_report", return_value=paid_report):
                paid_resp = client.get("/report/99999999-8888-7777-6666-555555555555")
                self.assertEqual(paid_resp.status_code, 200)
                paid_html = paid_resp.get_data(as_text=True)
                self.assertIn('id="document-readiness-badge"', paid_html)
                self.assertIn('id="policy-content-rendered"', paid_html)
                self.assertNotIn('id="sticky-conversion-bar"', paid_html)
                self.assertNotIn('id="mpesa-checkout-card"', paid_html)

    def test_system_prompt_includes_copy_paste_foreign_template_check_without_schema_changes(self):
        """Verifies Rule 12 (Copy-Paste & Foreign Template Check) is in SYSTEM_PROMPT while keeping JSON keys intact."""
        from services.rag_auditor import SYSTEM_PROMPT

        self.assertIn("12. COPY-PASTE & FOREIGN TEMPLATE CHECK:", SYSTEM_PROMPT)
        self.assertIn("CCPA", SYSTEM_PROMPT)
        self.assertIn("Social Security Number", SYSTEM_PROMPT)
        self.assertIn("Your Company Name", SYSTEM_PROMPT)
        self.assertIn("under 300 words", SYSTEM_PROMPT)
        self.assertIn("Section 29 (Duty to Notify)", SYSTEM_PROMPT)
        self.assertIn("without adding any new JSON keys", SYSTEM_PROMPT)
        # Ensure original required output schema keys remain intact
        for key in ('"risk_level"', '"overall_score"', '"core_criteria"', '"executive_summary"', '"violations"'):
            self.assertIn(key, SYSTEM_PROMPT)

    def test_sector_detection_prioritizes_homepage_metadata_and_prevents_law_firm_misclassification(self):
        """Verifies Real Estate & Valuation firms are NOT misclassified as Law Firms due to privacy-policy legal jargon."""
        from services.rag_auditor import detect_operational_sector, scrape_policy_from_url, SYSTEM_PROMPT

        # 1. Policy body loaded with legal jargon + /legal/privacy URL path, but root homepage is Real Estate & Valuation
        policy_with_legal_jargon = (
            "This Privacy Policy complies with statutory legal obligations, conveyancing disclosures, "
            "arbitration procedures, and advice from external advocates and legal services counsel under the Advocates Act."
        )
        homepage_meta = (
            "Title: Crystal Valuers & Property Managers Kenya ; "
            "Description: Leading Real Estate Valuation, Lettings & Property Management firm in Nairobi ; "
            "Headings: Commercial & Residential Property Valuations"
        )
        sec = detect_operational_sector(
            entity_name="Crystal Valuers LLP",
            domain="crystalvaluers.co.ke",
            policy_text=policy_with_legal_jargon,
            target_url="https://crystalvaluers.co.ke/legal/privacy-policy",
            homepage_metadata=homepage_meta,
        )
        self.assertFalse(sec["is_law_firm"])
        self.assertEqual(sec["sector"], "real_estate")
        self.assertEqual(sec["sector_label"], "Hospitality, Travel & Real Estate")

        # 2. General SME with legal jargon in its privacy policy is NOT misclassified as a Law Firm
        sme_sec = detect_operational_sector(
            entity_name="Savannah Solar Solutions Ltd",
            domain="savannahsolar.co.ke",
            policy_text=policy_with_legal_jargon,
            target_url="https://savannahsolar.co.ke/legal/privacy",
            homepage_metadata="Title: Savannah Solar | Clean Energy & Inverters Kenya ; Headings: Solar Installations",
        )
        self.assertFalse(sme_sec["is_law_firm"])
        self.assertEqual(sme_sec["sector_label"], "General Corporate & SME")

        # 3. Direct /privacy-policy URL scrape still fetches root homepage metadata (<title>, <meta description>, <h1>)
        root_html = (
            "<html><head>"
            "<title>Apex Valuers Kenya - Real Estate Valuation</title>"
            "<meta name='description' content='Trusted property valuation and real estate management in Nairobi.'>"
            "</head><body><h1>Property Valuations &amp; Estate Management</h1></body></html>"
        )
        policy_html = (
            "<html><head><title>Privacy Policy | Apex Valuers</title></head><body><main>"
            + ("We handle legal obligations, conveyancing records, and customer privacy under Kenya DPA 2019. " * 6)
            + "</main></body></html>"
        )

        def fake_get(url, **kwargs):
            resp = MagicMock()
            resp.encoding = "utf-8"
            resp.url = url
            resp.status_code = 200
            resp.text = policy_html if "privacy-policy" in url else root_html
            return resp

        with patch("services.rag_auditor.is_safe_public_url", return_value=True), \
             patch("services.rag_auditor.requests.Session.get", side_effect=fake_get):
            scraped = scrape_policy_from_url("https://apexvaluers.co.ke/privacy-policy")

        self.assertIn("Real Estate Valuation", scraped.get("homepage_metadata", ""))
        self.assertIn("Property Valuations & Estate Management", scraped.get("homepage_metadata", ""))

        # 4. SYSTEM_PROMPT includes the explicit anti-Law-Firm-misclassification rule
        self.assertIn("Do NOT classify an entity as a Law Firm or Legal Practice merely because its privacy policy contains legal terms", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
