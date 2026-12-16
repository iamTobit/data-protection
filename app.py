"""
Kenyan Data Protection (ODPC) Compliance Auditor SaaS.
Flask Application Entry Point.
"""

import os
import re
import json
import logging
import hashlib
import threading
from uuid import UUID
from datetime import datetime, timezone
from typing import Optional

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, Response, send_from_directory
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv

from database.connection import get_db_connection, test_connection, init_db
from services.rag_auditor import (
    scrape_policy_from_url,
    run_compliance_audit,
    build_missing_policy_audit,
    extract_text_from_file,
    is_terms_of_service,
    check_bot_wall_or_insufficient_content,
    format_policy_html,
    strip_markdown_for_text,
    generate_policy_pdf
)
from services.mpesa import (
    initiate_stk_push,
    parse_mpesa_callback,
    query_stk_status,
    format_phone_number
)
from services.email_service import send_payment_receipt

# Load environment configuration
load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s]: %(message)s"
)
logger = logging.getLogger("odpc_auditor_app")

# Audit Cache Version: bump to automatically invalidate stale cached scores across deployments
AUDIT_CACHE_VERSION = os.getenv("AUDIT_CACHE_VERSION", "v16").strip()

app = Flask(__name__)
# Secret key for session signing: prefer FLASK_SECRET_KEY, fallback to SECRET_KEY
configured_secret = (os.getenv("FLASK_SECRET_KEY") or os.getenv("SECRET_KEY") or "").strip()
if not configured_secret or configured_secret.startswith("odpc-compliance-secret-key"):
    if os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("PORT"):
        logger.warning(
            "FLASK_SECRET_KEY is not configured in production environment. "
            "Generating an ephemeral secret key. Set FLASK_SECRET_KEY in Railway Variables."
        )
    configured_secret = configured_secret or os.urandom(32).hex()
app.secret_key = configured_secret
REPORT_PRICE = int(os.getenv("REPORT_UNLOCK_PRICE_KES", "1"))

# Enforce safe maximum upload size (5 MB) & restrict extensions (.pdf, .docx, .txt)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
ALLOWED_FILE_EXTENSIONS = {".pdf", ".docx", ".txt"}

# Rate limiting to protect against API scraping and credit draining
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["300 per day", "60 per hour"],
    storage_uri="memory://"
)


@app.errorhandler(413)
def request_entity_too_large(error):
    msg = "Uploaded file exceeds the maximum allowed limit of 5 MB."
    if request.is_json:
        return jsonify({"success": False, "error": msg}), 413
    flash(msg, "error")
    return redirect(url_for("index"))


# -------------------------------------------------------------------------
# Template Filters & Helpers
# -------------------------------------------------------------------------
@app.template_filter("from_json")
def from_json_filter(val):
    if isinstance(val, (dict, list)):
        return val
    try:
        return json.loads(val)
    except Exception:
        return {}


@app.context_processor
def inject_support_info():
    """Provides central dynamic support phone configuration to all Jinja templates."""
    support_phone = os.getenv("SUPPORT_PHONE", "0185376644").strip()
    digits = re.sub(r'\D', '', support_phone)
    if digits.startswith("0") and len(digits) == 10:
        wa_num = "254" + digits[1:]
        formatted_phone = f"+254 {digits[1:4]} {digits[4:7]} {digits[7:]}"
    elif digits.startswith("254") and len(digits) == 12:
        wa_num = digits
        formatted_phone = f"+254 {digits[3:6]} {digits[6:9]} {digits[9:]}"
    else:
        wa_num = "254185376644"
        formatted_phone = "+254 185 376 644"
    current_price = int(os.getenv("REPORT_UNLOCK_PRICE_KES", str(REPORT_PRICE)))
    site_base_url = os.getenv("SITE_BASE_URL", "https://seraguard.co.ke").strip().rstrip("/")
    return {
        "support_phone_raw": support_phone,
        "support_phone_formatted": formatted_phone,
        "support_phone_wa": wa_num,
        "report_price": current_price,
        "report_price_formatted": f"{current_price:,}",
        "site_base_url": site_base_url,
        "google_site_verification": os.getenv("GOOGLE_SITE_VERIFICATION", "").strip(),
    }


@app.after_request
def add_seo_security_headers(response):
    """Prevents search engine indexing of private audit reports, downloads, and API responses."""
    path = request.path or ""
    if path.startswith(("/report/", "/download/", "/api/", "/health")):
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    return response


def is_simulation_allowed() -> bool:
    """
    Simulation is enabled in:
    1. Pure M-Pesa sandbox mode (MPESA_ENV == 'sandbox').
    2. Local development/debug mode (FLASK_ENV == 'development' or FLASK_DEBUG == '1' or app.debug),
       as long as the application is not deployed in production on Railway.
    """
    mpesa_env = (os.getenv("MPESA_ENV") or os.getenv("MPESA_ENVIRONMENT") or "production").strip().lower()
    if mpesa_env == "sandbox":
        return True

    is_dev = (
        os.getenv("FLASK_ENV", "").lower() == "development"
        or os.getenv("FLASK_DEBUG", "").lower() in ("1", "true")
        or bool(app.debug)
    )
    is_railway_prod = bool(os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RAILWAY_STATIC_URL"))
    return is_dev and not is_railway_prod


# -------------------------------------------------------------------------
# Database Storage & Caching Helpers
# -------------------------------------------------------------------------
def find_recent_cached_audit(input_text: str, force_fresh: bool = False) -> Optional[str]:
    """
    Checks for an identical audit submitted within the past 24 hours using
    sha256 hashing prefixed with AUDIT_CACHE_VERSION. Prevents bots from repeatedly
    draining LLM API tokens. If force_fresh is True or the cached audit is unpaid
    and has a degraded score (<= 25), bypasses cache so fresh, accurate analysis runs.
    """
    if force_fresh:
        return None
    try:
        normalized_text = input_text.strip()
        versioned_input = f"{AUDIT_CACHE_VERSION}:{normalized_text}"
        input_hash = hashlib.sha256(versioned_input.encode("utf-8")).hexdigest()

        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, full_report, is_paid FROM audit_reports
                    WHERE encode(sha256(convert_to(%s || ':' || raw_input_text, 'UTF8')), 'hex') = %s
                      AND created_at >= NOW() - INTERVAL '24 hours'
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    (AUDIT_CACHE_VERSION, input_hash)
                )
                row = cur.fetchone()
                if row:
                    is_paid = bool(row.get("is_paid"))
                    full_rep = row.get("full_report")
                    if isinstance(full_rep, str):
                        try:
                            full_rep = json.loads(full_rep)
                        except Exception:
                            full_rep = {}
                    if isinstance(full_rep, dict):
                        cached_score = full_rep.get("overall_score") or full_rep.get("compliance_score") or 0
                        # NEVER reuse an unpaid cached report if overall_score <= 25 (e.g. failed scrape / fallback)
                        if not is_paid and cached_score <= 25:
                            logger.info(
                                "Found cached audit %s with degraded unpaid score (%d/100 <= 25). Bypassing cache to re-audit fresh.",
                                row["id"], cached_score
                            )
                            return None
                    return str(row["id"])
    except Exception as e:
        logger.warning("Cache lookup error: %s", e)
    return None


def save_audit_report(
    target_url_or_name: str,
    raw_input_text: str,
    audit_result: dict
) -> str:
    """
    Persists a completed compliance audit report in the audit_reports table.
    Includes AUDIT_CACHE_VERSION and versioned input SHA-256 hash in metadata.
    
    Returns:
        str: Generated UUID string for the report.
    """
    normalized_text = raw_input_text.strip()
    versioned_input = f"{AUDIT_CACHE_VERSION}:{normalized_text}"
    input_hash = hashlib.sha256(versioned_input.encode("utf-8")).hexdigest()

    full_rep = audit_result.get("full_report") or {}
    if isinstance(full_rep, dict):
        full_rep["cache_version"] = AUDIT_CACHE_VERSION
        full_rep["input_hash"] = input_hash
        clean_entity = full_rep.get("entity_name")
        if clean_entity and clean_entity.lower() not in ["the organization", "unknown"]:
            if (
                re.search(r'\.(pdf|docx|doc|txt)$', target_url_or_name, re.IGNORECASE)
                or "uploaded policy" in target_url_or_name.lower()
                or "submitted policy" in target_url_or_name.lower()
                or ("appendix" in target_url_or_name.lower() and clean_entity.lower() in target_url_or_name.lower())
            ):
                target_url_or_name = clean_entity

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO audit_reports (
                    target_url_or_name,
                    raw_input_text,
                    risk_level,
                    teaser_summary,
                    full_report,
                    compliant_rewrite,
                    is_paid
                )
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, false)
                RETURNING id;
                """,
                (
                    target_url_or_name,
                    raw_input_text,
                    audit_result.get("risk_level", "Medium"),
                    json.dumps(audit_result.get("teaser_summary", {})),
                    json.dumps(full_rep),
                    audit_result.get("compliant_rewrite", "")
                )
            )
            row = cur.fetchone()
            report_id = str(row["id"]) if isinstance(row, dict) else str(row[0])
            risk = audit_result.get("risk_level", "Medium")
            logger.info("Saved new audit report: %s (Risk: %s, CacheHash: %s...)", report_id, risk, input_hash[:8])
            return report_id


def fetch_audit_report(report_id: str) -> dict:
    """Retrieves an audit report by its UUID."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, target_url_or_name, raw_input_text, risk_level,
                       teaser_summary, full_report, compliant_rewrite,
                       is_paid, mpesa_checkout_id, mpesa_receipt_number,
                       phone_number, customer_email, created_at, updated_at
                FROM audit_reports
                WHERE id = %s::uuid;
                """,
                (report_id,)
            )
            report = cur.fetchone()
            if not report:
                return None
            return dict(report)


def generate_ondemand_policy_for_audit(audit_id: str) -> Optional[str]:
    """
    Generates the bespoke replacement policy on demand when an audit is confirmed PAID.
    Avoids burning LLM tokens upfront during free scans, reducing token consumption by >60%.
    """
    try:
        report = fetch_audit_report(audit_id)
        if not report:
            return None

        full_report = report.get("full_report") or {}
        if isinstance(full_report, str):
            try:
                full_report = json.loads(full_report)
            except Exception:
                full_report = {}

        violations = full_report.get("violations", [])
        overall_score = full_report.get("overall_score")
        if overall_score is None:
            overall_score = full_report.get("compliance_score", 0)
        requires_redraft = (overall_score < 95) and (len(violations) > 0)
        if not requires_redraft:
            return None

        existing_rewrite = report.get("compliant_rewrite", "")
        is_static_fallback = (
            not existing_rewrite
            or existing_rewrite.startswith("# ODPC-COMPLIANT PRIVACY POLICY\n**Governed")
            or "Version 3.0 (ODPC Aligned)" in existing_rewrite
        )
        if existing_rewrite and len(existing_rewrite.strip()) > 200 and not is_static_fallback:
            return existing_rewrite

        raw_text = report.get("raw_input_text", "")
        clean_entity = full_report.get("entity_name") or "The Organization"
        clean_domain = full_report.get("domain") or "company.co.ke"

        from services.rag_auditor import retrieve_relevant_legal_context, generate_compliant_policy_with_llm, detect_operational_sector
        legal_chunks = retrieve_relevant_legal_context(raw_text)
        fallback_draft = full_report.get("compliant_policy_draft") or ""
        sector_info = full_report.get("sector_info")
        if not sector_info:
            sector_info = detect_operational_sector(clean_entity, clean_domain, raw_text, report.get("target_url_or_name", ""))

        logger.info("Generating ON-DEMAND bespoke replacement policy for paid audit %s (%s, Sector: %s)...", audit_id, clean_entity, sector_info.get("sector"))
        bespoke_draft = generate_compliant_policy_with_llm(
            document_text=raw_text,
            entity_name=clean_entity,
            domain=clean_domain,
            violations=violations,
            legal_chunks=legal_chunks,
            fallback_draft=fallback_draft,
            sector_info=sector_info
        )

        if not bespoke_draft or len(bespoke_draft.strip()) == 0:
            logger.warning("Bespoke draft returned empty for audit %s; retaining existing draft.", audit_id)
            return existing_rewrite or fallback_draft

        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE audit_reports
                    SET compliant_rewrite = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s::uuid;
                    """,
                    (bespoke_draft, audit_id)
                )

        logger.info("Successfully generated and saved on-demand bespoke policy for audit %s (%d chars).", audit_id, len(bespoke_draft))
        return bespoke_draft

    except Exception as e:
        logger.exception("Failed to generate on-demand policy for audit %s: %s", audit_id, e)
        return None


def _post_payment_fulfillment_task(audit_id: str, receipt_code: str, amount_kes: int) -> None:
    """
    Background worker executed on a daemon thread immediately after M-Pesa confirmation:
    1. Generates the on-demand ODPC-compliant Privacy Policy if needed.
    2. Renders the PDF attachment (SeraGuard_ODPC_Policy.pdf).
    3. Dispatches the Resend HTML receipt email to customer_email.
    Wrapped in try/except so errors never affect Safaricom's 200 OK or report unlocking.
    """
    try:
        policy_text = generate_ondemand_policy_for_audit(audit_id)
        report = fetch_audit_report(audit_id)
        if not report:
            return

        customer_email = (report.get("customer_email") or "").strip()
        if not customer_email:
            logger.info("No customer_email stored for audit %s; skipping Resend receipt.", audit_id)
            return

        full_report = report.get("full_report") or {}
        if isinstance(full_report, str):
            try:
                full_report = json.loads(full_report)
            except Exception:
                full_report = {}

        entity_name = (
            (full_report.get("entity_name") if isinstance(full_report, dict) else None)
            or report.get("target_url_or_name")
            or "Your Organization"
        )
        final_policy = policy_text or report.get("compliant_rewrite") or ""
        pdf_bytes = None
        if final_policy and len(final_policy.strip()) > 100:
            try:
                pdf_bytes = generate_policy_pdf(final_policy, entity_name, audit_id)
            except Exception as pdf_err:
                logger.warning("PDF generation failed before receipt email for audit %s: %s", audit_id, pdf_err)

        site_base_url = os.getenv("SITE_BASE_URL", "https://seraguard.co.ke").strip().rstrip("/")
        report_url = f"{site_base_url}/report/{audit_id}"
        send_payment_receipt(
            to_email=customer_email,
            entity_name=entity_name,
            audit_id=audit_id,
            mpesa_receipt=receipt_code,
            amount_kes=amount_kes,
            report_url=report_url,
            pdf_bytes=pdf_bytes,
        )
    except Exception as bg_err:
        logger.exception("Background post-payment fulfillment/email error for audit %s: %s", audit_id, bg_err)


# -------------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------------

@app.route("/")
def index():
    """
    Landing page: features Kenyan ODPC compliance badge, value proposition,
    and the 3-in-1 scanner input (URL scanner, raw text paste, or file upload).
    """
    return render_template("index.html")


@app.route("/api/audit", methods=["POST"])
@limiter.limit("5 per minute; 25 per hour")
def run_audit_endpoint():
    """
    Endpoint that accepts:
      1. Website URL, OR
      2. Raw pasted policy text, OR
      3. Uploaded policy document (.pdf, .docx, .txt).
    Performs guardrail verification, RAG audit pipeline, caching, and returns redirect.
    """
    try:
        if request.is_json:
            data = request.get_json()
            scan_type = data.get("scan_type", "url")
            target_url = data.get("target_url", "").strip()
            policy_text = data.get("policy_text", "").strip()
            entity_name = data.get("entity_name", "").strip()
            scratch_entity_name = (data.get("scratch_entity_name") or entity_name or "").strip()
            scratch_location_url = (data.get("scratch_location_url") or data.get("website_or_location") or "").strip()
            scratch_data_collected = (data.get("scratch_data_collected") or data.get("data_collected") or "").strip()
        else:
            scan_type = request.form.get("scan_type", "url")
            target_url = request.form.get("target_url", "").strip()
            policy_text = request.form.get("policy_text", "").strip()
            # Resolve entity_name safely across file/text tabs
            entity_names = [v.strip() for v in request.form.getlist("entity_name") if v.strip()]
            entity_name = entity_names[0] if entity_names else ""
            scratch_entity_name = request.form.get("scratch_entity_name", "").strip()
            scratch_location_url = request.form.get("scratch_location_url", "").strip()
            scratch_data_collected = request.form.get("scratch_data_collected", "").strip()

        document_text = ""
        source_label = ""
        is_missing_policy = False
        missing_summary_override = None
        explicit_entity_override = ""
        homepage_metadata = ""

        # Option 1: URL Scanner (with graceful missing / empty /privacy fallback)
        if scan_type == "url":
            if not target_url:
                msg = "Please provide a valid website URL."
                if request.is_json:
                    return jsonify({"success": False, "error": msg}), 400
                flash(msg, "error")
                return redirect(url_for("index"))

            logger.info("Initiating scrape for: %s", target_url)
            scrape_res = scrape_policy_from_url(target_url)
            document_text = scrape_res["text"]
            page_title = (scrape_res.get("title") or "").strip()
            source_label = f"{page_title} | {target_url}" if page_title else target_url
            is_missing_policy = bool(scrape_res.get("is_missing_policy"))
            homepage_metadata = (scrape_res.get("homepage_metadata") or "").strip()

            if is_missing_policy:
                document_text = (
                    f"MISSING PRIVACY POLICY BASELINE (WEBSITE HOMEPAGE CONTEXT)\n"
                    f"Website URL: {target_url}\n"
                    f"Detected Brand / Page Title: {page_title or target_url}\n\n"
                    f"Homepage Business Context:\n{document_text}"
                )
            else:
                bot_err = check_bot_wall_or_insufficient_content(document_text)
                if bot_err:
                    if request.is_json:
                        return jsonify({"success": False, "error": bot_err}), 400
                    flash(bot_err, "error")
                    return redirect(url_for("index"))

        # Option 2: File Upload (.pdf, .docx, .txt)
        elif scan_type == "file":
            uploaded_file = request.files.get("policy_file")
            if not uploaded_file or not uploaded_file.filename:
                msg = "Please select a valid Privacy Policy file (.pdf, .docx, or .txt) to upload."
                if request.is_json:
                    return jsonify({"success": False, "error": msg}), 400
                flash(msg, "error")
                return redirect(url_for("index"))

            ext = os.path.splitext(uploaded_file.filename)[1].lower()
            if ext not in ALLOWED_FILE_EXTENSIONS:
                msg = f"Unsupported file type '{ext}'. Please upload a .pdf, .docx, or .txt file."
                if request.is_json:
                    return jsonify({"success": False, "error": msg}), 400
                flash(msg, "error")
                return redirect(url_for("index"))

            document_text, file_title = extract_text_from_file(uploaded_file, uploaded_file.filename)
            source_label = entity_name or file_title or "Uploaded Policy Document"

        # Option 3: Generate New Policy From Scratch (No Existing Policy Yet)
        elif scan_type in ("scratch", "generate"):
            if not scratch_entity_name:
                msg = "Please enter your Business or Organization Name to generate a new ODPC-compliant Privacy Policy."
                if request.is_json:
                    return jsonify({"success": False, "error": msg}), 400
                flash(msg, "error")
                return redirect(url_for("index"))

            is_missing_policy = True
            explicit_entity_override = scratch_entity_name
            missing_summary_override = (
                "No existing privacy notice published — initial ODPC baseline policy generated. "
                "Unlock below to generate and download your bespoke, sector-tailored Privacy Policy aligned with "
                "the Kenya Data Protection Act, 2019 and General Regulations, 2021."
            )
            url_in_loc = re.search(r"https?://[^\s,;|]+", scratch_location_url)
            source_label = f"{scratch_entity_name} | {url_in_loc.group(0)}" if url_in_loc else scratch_entity_name
            entity_name = scratch_entity_name
            document_text = (
                "NEW PRIVACY POLICY GENERATION INTAKE (NO EXISTING PRIVACY NOTICE PUBLISHED)\n"
                f"Business / Organization Name: {scratch_entity_name}\n"
                f"Website URL & Physical Address / Town: {scratch_location_url or 'Kenya (not specified)'}\n"
                f"Personal Data Collected & Operational Activities: "
                f"{scratch_data_collected or 'Standard customer contact inquiries, service delivery records, and payment references.'}\n"
            )

        # Option 4: Raw Text Paste
        else:
            if not policy_text or len(policy_text.strip()) < 100:
                msg = "Privacy Policy text must be at least 100 characters to perform a compliance audit."
                if request.is_json:
                    return jsonify({"success": False, "error": msg}), 400
                flash(msg, "error")
                return redirect(url_for("index"))

            document_text = policy_text.strip()
            source_label = entity_name or "Submitted Policy Document"

        # Guardrail check: detect Terms of Service / Terms & Conditions (skip for missing-policy / generate-new intake)
        if not is_missing_policy and is_terms_of_service(document_text):
            warning_msg = (
                "The submitted document appears to be a 'Terms of Service' or 'Terms and Conditions' "
                "agreement rather than a Privacy Policy. The Kenya Data Protection Act, 2019 regulates "
                "data protection notices and privacy policies. Please upload or paste your organization's "
                "Privacy Policy / Privacy Notice instead."
            )
            if request.is_json:
                return jsonify({"success": False, "error": warning_msg, "is_tos": True}), 400
            flash(warning_msg, "error")
            return redirect(url_for("index"))

        # Duplicate-input cache check (prevents draining LLM credits)
        force_fresh = (
            request.args.get("refresh") in ["1", "true"] or
            request.args.get("fresh") in ["1", "true"] or
            (request.is_json and data.get("refresh") in [True, "1", "true"]) or
            (not request.is_json and request.form.get("refresh") in ["1", "true"])
        )
        cached_id = find_recent_cached_audit(document_text, force_fresh=force_fresh)
        if cached_id:
            logger.info("Reusing cached audit report: %s", cached_id)
            redirect_url = url_for("view_report", audit_id=cached_id)
            if request.is_json:
                return jsonify({
                    "success": True,
                    "audit_id": cached_id,
                    "redirect_url": redirect_url,
                    "cached": True
                })
            return redirect(redirect_url)

        # Execute missing-policy baseline builder OR standard RAG audit
        if is_missing_policy:
            audit_result = build_missing_policy_audit(
                business_context=document_text,
                target_url_or_name=source_label,
                explicit_entity_name=explicit_entity_override,
                summary_override=missing_summary_override,
                homepage_metadata=homepage_metadata,
            )
        else:
            audit_result = run_compliance_audit(
                document_text=document_text,
                target_url_or_name=source_label,
                homepage_metadata=homepage_metadata,
            )

        clean_entity_name = (
            audit_result.get("full_report", {}).get("entity_name")
            or audit_result.get("teaser_summary", {}).get("entity_name")
        )
        if not entity_name and clean_entity_name and clean_entity_name.strip().lower() not in ["the organization", "unknown"]:
            final_target_name = clean_entity_name.strip()
        else:
            final_target_name = source_label

        # Store in PostgreSQL database
        report_id = save_audit_report(
            target_url_or_name=final_target_name,
            raw_input_text=document_text,
            audit_result=audit_result
        )

        redirect_url = url_for("view_report", audit_id=report_id)

        if request.is_json:
            return jsonify({
                "success": True,
                "audit_id": report_id,
                "redirect_url": redirect_url
            })

        return redirect(redirect_url)

    except ValueError as ve:
        logger.warning("Validation or scraping error during audit: %s", ve)
        if request.is_json:
            return jsonify({"success": False, "error": str(ve)}), 400
        flash(str(ve), "error")
        return redirect(url_for("index"))
    except Exception as e:
        logger.exception("Unexpected error during audit: %s", e)
        msg = f"An unexpected error occurred during the audit: {e}"
        if request.is_json:
            return jsonify({"success": False, "error": msg}), 500
        flash(msg, "error")
        return redirect(url_for("index"))


@app.route("/report/<audit_id>")
def view_report(audit_id):
    """
    Displays the compliance audit report.
    - If is_paid is FALSE: server-side paywall ensures locked violations' details
      and the full Replacement Policy Draft are NOT sent in HTML or JSON.
    - If is_paid is TRUE: displays all violations and renders the clean, bleached
      HTML replacement policy.
    """
    try:
        report = fetch_audit_report(audit_id)
        if not report:
            flash("Audit report not found or expired.", "error")
            return redirect(url_for("index"))

        is_paid = bool(report.get("is_paid")) and bool(report.get("mpesa_receipt_number"))
        teaser_summary = report.get("teaser_summary") or {}
        full_report = report.get("full_report") or {}

        if isinstance(teaser_summary, str):
            teaser_summary = json.loads(teaser_summary)
        if isinstance(full_report, str):
            full_report = json.loads(full_report)

        violations_all = full_report.get("violations", [])
        first_violation = violations_all[0] if violations_all else None

        overall_score = full_report.get("overall_score")
        if overall_score is None:
            overall_score = full_report.get("compliance_score")
        if overall_score is None:
            core_crit = full_report.get("core_criteria")
            if core_crit:
                from services.rag_auditor import calculate_score_from_criteria
                overall_score = calculate_score_from_criteria(core_crit)
            else:
                overall_score = 50
        overall_score = int(overall_score)
        projected_score = min(98, max(95, overall_score + 35))
        executive_summary = full_report.get("executive_summary", "")

        # Guard: If submitted policy passes compliance, no replacement redraft is required
        requires_redraft = (overall_score < 95) and (len(violations_all) > 0)

        # Server-side redaction for unpaid previews:
        # If policy passed compliance (requires_redraft is False): no paywall and no draft
        if not requires_redraft:
            locked_violations = []
            full_compliant_draft = None
            compliant_rewrite_html = None
        elif is_paid:
            locked_violations = violations_all[1:] if len(violations_all) > 1 else []
            full_compliant_draft = report.get("compliant_rewrite", "")
            # If paid and bespoke draft has not yet been generated (lazy generation), generate on-demand!
            is_static_fallback = (
                not full_compliant_draft
                or full_compliant_draft.startswith("# ODPC-COMPLIANT PRIVACY POLICY\n**Governed")
                or "Version 3.0 (ODPC Aligned)" in full_compliant_draft
            )
            if requires_redraft and is_static_fallback:
                bespoke = generate_ondemand_policy_for_audit(audit_id)
                if bespoke:
                    full_compliant_draft = bespoke
            compliant_rewrite_html = format_policy_html(full_compliant_draft)
        else:
            locked_violations = []
            if len(violations_all) > 1:
                for idx, v in enumerate(violations_all[1:], start=2):
                    locked_violations.append({
                        "id": v.get("id", idx),
                        "title": v.get("title", "Statutory DPA Alignment Gap"),
                        "severity": v.get("severity", "High"),
                        "citation": v.get("citation", "Kenya Data Protection Act, 2019"),
                        "explanation": None,  # Redacted server-side
                        "recommended_fix": None  # Redacted server-side
                    })
            full_compliant_draft = ""  # NEVER transmit full draft if unpaid
            compliant_rewrite_html = ""

        mpesa_env = (os.getenv("MPESA_ENV") or os.getenv("MPESA_ENVIRONMENT") or "production").strip().lower()

        target_display_name = (
            (full_report.get("entity_name") if isinstance(full_report, dict) else None)
            or report.get("target_url_or_name")
            or "Organization Privacy Policy"
        )

        return render_template(
            "report.html",
            report=report,
            full_report=full_report,
            target_display_name=target_display_name,
            audit_id=audit_id,
            is_paid=is_paid,
            requires_redraft=requires_redraft,
            risk_level=report.get("risk_level", "High"),
            overall_score=overall_score,
            projected_score=projected_score,
            executive_summary=executive_summary,
            first_violation=first_violation,
            locked_violations=locked_violations,
            all_violations=violations_all,
            compliant_rewrite=full_compliant_draft,
            compliant_rewrite_html=compliant_rewrite_html,
            report_price=REPORT_PRICE,
            mpesa_env=mpesa_env,
            show_sandbox=is_simulation_allowed()
        )
    except Exception as e:
        logger.exception("Error rendering report %s: %s", audit_id, e)
        flash(f"Error loading report: {e}", "error")
        return redirect(url_for("index"))


@app.route("/download/<audit_id>/<file_format>")
def download_report_policy(audit_id, file_format):
    """
    Secure server-side download endpoint:
    Verifies that the audit is confirmed PAID with a valid MpesaReceiptNumber
    before allowing download of the replacement policy in TXT or PDF format.
    """
    try:
        report = fetch_audit_report(audit_id)
        if not report:
            flash("Audit report not found.", "error")
            return redirect(url_for("index"))

        is_paid = bool(report.get("is_paid")) and bool(report.get("mpesa_receipt_number"))
        if not is_paid:
            flash("Access denied: You must complete payment via M-Pesa to download the compliance draft.", "error")
            return redirect(url_for("view_report", audit_id=audit_id))

        policy_text = report.get("compliant_rewrite", "")
        if not policy_text or policy_text.startswith("# ODPC-COMPLIANT PRIVACY POLICY\n**Governed") or "Version 3.0 (ODPC Aligned)" in policy_text:
            bespoke = generate_ondemand_policy_for_audit(audit_id)
            if bespoke:
                policy_text = bespoke

        if not policy_text:
            flash("Policy draft content is empty.", "error")
            return redirect(url_for("view_report", audit_id=audit_id))

        full_report = report.get("full_report") or {}
        if isinstance(full_report, str):
            try:
                full_report = json.loads(full_report)
            except Exception:
                full_report = {}

        clean_entity = full_report.get("entity_name") or report.get("target_url_or_name", "Organization")
        org_name = clean_entity.strip()
        safe_org = re.sub(r'[^\w\-]', '_', org_name)[:30]

        fmt = file_format.lower()
        if fmt == "pdf":
            pdf_bytes = generate_policy_pdf(policy_text, org_name, audit_id)
            return Response(
                pdf_bytes,
                mimetype="application/pdf",
                headers={
                    "Content-Disposition": f"attachment; filename=ODPC_Compliant_Policy_{safe_org}_{audit_id[:8]}.pdf"
                }
            )
        else:  # txt
            clean_txt = strip_markdown_for_text(policy_text)
            return Response(
                clean_txt,
                mimetype="text/plain; charset=utf-8",
                headers={
                    "Content-Disposition": f"attachment; filename=ODPC_Compliant_Policy_{safe_org}_{audit_id[:8]}.txt"
                }
            )

    except Exception as e:
        logger.exception("Error generating download for %s (%s): %s", audit_id, file_format, e)
        flash(f"Error generating download: {e}", "error")
        return redirect(url_for("view_report", audit_id=audit_id))


@app.route("/api/pay/<audit_id>", methods=["POST"])
@app.route("/api/pay/stk-push/<audit_id>", methods=["POST"])
def initiate_payment_endpoint(audit_id):
    """
    Triggers an M-Pesa STK Push prompt for KES 1,000 to the user's phone.
    Requires clickwrap acceptance of Terms of Service (accepted_terms: true).
    """
    try:
        report = fetch_audit_report(audit_id)
        if not report:
            return jsonify({"success": False, "error": "Audit report not found."}), 404

        if report.get("is_paid") and report.get("mpesa_receipt_number"):
            return jsonify({"success": True, "message": "Report is already unlocked!", "is_paid": True})

        data = request.get_json() or request.form
        accepted_terms = data.get("accepted_terms")
        if not accepted_terms or str(accepted_terms).lower() not in ("true", "1"):
            return jsonify({
                "success": False,
                "error": "You must review and agree to the Terms of Service and statutory disclaimer before proceeding."
            }), 400

        phone_number = data.get("phone_number", "").strip()
        customer_email = data.get("customer_email", "").strip()

        if not phone_number:
            return jsonify({"success": False, "error": "Phone number is required."}), 400
        if customer_email and not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", customer_email):
            return jsonify({"success": False, "error": "Please enter a valid email address for your receipt."}), 400

        # Initiate Daraja STK Push
        charge_amount = int(os.getenv("REPORT_UNLOCK_PRICE_KES", str(REPORT_PRICE)))
        account_ref = f"ODPC-{audit_id[:8]}"
        stk_result = initiate_stk_push(
            phone_number=phone_number,
            amount=charge_amount,
            account_ref=account_ref,
            audit_id=audit_id
        )

        if not stk_result.get("success"):
            return jsonify({
                "success": False,
                "error": stk_result.get("error", "Failed to initiate M-Pesa STK push.")
            }), 400

        checkout_id = stk_result.get("checkout_request_id")

        # Save checkout_request_id, phone, and customer_email to the audit report record
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE audit_reports
                    SET mpesa_checkout_id = %s,
                        phone_number = %s,
                        customer_email = COALESCE(NULLIF(%s, ''), customer_email),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s::uuid;
                    """,
                    (checkout_id, phone_number, customer_email, audit_id)
                )

        return jsonify({
            "success": True,
            "checkout_id": checkout_id,
            "message": stk_result.get("customer_message"),
            "is_simulation": stk_result.get("is_simulation", False)
        })

    except Exception as e:
        logger.exception("Payment initiation failed for audit %s: %s", audit_id, e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/mpesa/callback", methods=["POST"])
def mpesa_callback():
    """
    Safaricom Daraja Webhook Callback endpoint with spoofing protection.
    1. Validates secret token if MPESA_CALLBACK_SECRET is configured.
    2. Verifies transaction status with Daraja STK Push Query if credentials are live.
    3. Confirms payment and unlocks report only on verified success.
    """
    try:
        # Validate secret token if configured
        expected_secret = os.getenv("MPESA_CALLBACK_SECRET", "").strip()
        if expected_secret:
            received_secret = (
                request.args.get("secret") or 
                request.args.get("token") or 
                request.headers.get("X-Mpesa-Secret-Token", "")
            ).strip()
            if received_secret != expected_secret:
                logger.warning("Rejected spoofed M-Pesa callback: secret token mismatch.")
                return jsonify({"ResultCode": 1, "ResultDesc": "Unauthorized callback access."}), 401

        callback_data = request.get_json(force=True, silent=True) or {}
        logger.info("Received M-Pesa Callback: %s", json.dumps(callback_data))

        parsed = parse_mpesa_callback(callback_data)
        checkout_id = parsed.get("checkout_request_id")
        result_code = parsed.get("result_code")
        receipt = parsed.get("mpesa_receipt_number")

        logger.info(
            "M-Pesa Callback parsed: CheckoutID=%s, ResultCode=%s, Receipt=%s",
            checkout_id, result_code, receipt
        )

        if parsed.get("success") and checkout_id:
            # Query Daraja API to verify directly with Safaricom if live credentials exist
            consumer_key = os.getenv("MPESA_CONSUMER_KEY", "").strip()
            if consumer_key and not checkout_id.startswith("ws_CO_"):
                stk_status = query_stk_status(checkout_id)
                if not stk_status.get("success"):
                    logger.warning(
                        "Daraja STK push query verification failed for %s: %s",
                        checkout_id, stk_status.get("result_desc")
                    )
                    return jsonify({"ResultCode": 1, "ResultDesc": "Direct STK verification failed."}), 200

            # Payment verified: unlock report
            receipt_code = receipt or f"MPESA-{datetime.now().strftime('%d%H%M%S')}"
            paid_audit_id = None
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE audit_reports
                        SET is_paid = true,
                            mpesa_receipt_number = %s,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE mpesa_checkout_id = %s
                        RETURNING id;
                        """,
                        (receipt_code, checkout_id)
                    )
                    row = cur.fetchone()
                    if row:
                        paid_audit_id = str(row["id"])
            logger.info("Audit report associated with CheckoutID '%s' marked as PAID (Receipt: %s).", checkout_id, receipt_code)
            if paid_audit_id:
                amount_paid = parsed.get("amount") or int(os.getenv("REPORT_UNLOCK_PRICE_KES", str(REPORT_PRICE)))
                try:
                    threading.Thread(
                        target=_post_payment_fulfillment_task,
                        args=(paid_audit_id, receipt_code, int(round(float(amount_paid)))),
                        daemon=True,
                    ).start()
                except Exception as thread_err:
                    logger.warning("Could not start post-payment email thread for audit %s: %s", paid_audit_id, thread_err)
        else:
            logger.warning(
                "M-Pesa payment unsuccessful or cancelled for CheckoutID %s: %s",
                checkout_id, parsed.get("result_desc")
            )

        return jsonify({"ResultCode": 0, "ResultDesc": "Callback processed successfully."}), 200

    except Exception as e:
        logger.exception("Error processing Safaricom M-Pesa callback: %s", e)
        return jsonify({"ResultCode": 1, "ResultDesc": f"Callback processing error: {e}"}), 200


@app.route("/api/report/<audit_id>/status", methods=["GET"])
def report_status_polling(audit_id):
    """
    Polling endpoint: frontend checks this after triggering the M-Pesa STK push.
    Unlocks report as soon as is_paid is confirmed with a receipt.
    """
    try:
        report = fetch_audit_report(audit_id)
        if not report:
            return jsonify({"success": False, "error": "Report not found."}), 404

        is_paid = bool(report.get("is_paid")) and bool(report.get("mpesa_receipt_number"))
        return jsonify({
            "success": True,
            "audit_id": audit_id,
            "is_paid": is_paid,
            "risk_level": report.get("risk_level"),
            "mpesa_receipt_number": report.get("mpesa_receipt_number")
        })
    except Exception as e:
        logger.error("Error polling report status: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/pay/simulate-sandbox/<audit_id>", methods=["POST"])
@app.route("/simulate-payment/<audit_id>", methods=["POST"])
@app.route("/mock-pay/<audit_id>", methods=["POST"])
def simulate_sandbox_payment(audit_id):
    """
    Sandbox / Test Helper: Simulates an immediate successful M-Pesa confirmation
    for testing the unlock flow locally without live Safaricom credentials.
    Strictly blocked with 403 Forbidden in production environments.
    """
    if not is_simulation_allowed():
        return jsonify({"error": "Payment simulation is disabled in production. Please complete payment via Lipa Na M-Pesa Online."}), 403

    try:
        report = fetch_audit_report(audit_id)
        if report and report.get("is_paid") and report.get("compliant_rewrite") and len(str(report.get("compliant_rewrite", "")).strip()) > 200:
            logger.info("Report %s is already paid and unlocked. Returning existing confirmation.", audit_id)
            return jsonify({
                "success": True,
                "message": "Report already unlocked",
                "receipt": report.get("mpesa_receipt_number")
            }), 200

        simulated_receipt = f"SHG{datetime.now().strftime('%d%H%M%S')}AA"
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE audit_reports
                    SET is_paid = true,
                        mpesa_receipt_number = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s::uuid;
                    """,
                    (simulated_receipt, audit_id)
                )

        logger.info("Simulated sandbox payment successful for audit %s. Receipt: %s", audit_id, simulated_receipt)
        generate_ondemand_policy_for_audit(audit_id)
        return jsonify({
            "success": True,
            "message": "Simulated payment successful! Full report unlocked.",
            "receipt": simulated_receipt
        })
    except Exception as e:
        logger.exception("Sandbox payment simulation failed: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/odpc-compliance-checklist")
def odpc_checklist_page():
    """Public SEO guide: 10-point Kenya Data Protection Act 2019 & ODPC compliance checklist."""
    return render_template("odpc_checklist.html")


@app.route("/privacy-policy-generator-kenya")
def privacy_generator_kenya_page():
    """Public SEO landing page: ODPC-compliant Privacy Policy generator for Kenyan sectors."""
    return render_template("privacy_generator_kenya.html")


@app.route("/odpc-fines-and-penalties")
def odpc_penalties_page():
    """Public SEO guide: ODPC fines, Section 63 penalties, and enforcement triggers in Kenya."""
    return render_template("odpc_penalties.html")


@app.route("/dpo-requirements-kenya")
def dpo_requirements_page():
    """Public SEO guide: Conditional Data Protection Officer (DPO) requirements under Section 24."""
    return render_template("dpo_requirements.html")


@app.route("/privacy-policy")
def privacy_policy_page():
    """Renders the application's own Privacy Notice."""
    return render_template("privacy_policy.html")


@app.route("/terms")
def terms_page():
    """Renders the application's Terms of Service."""
    return render_template("terms.html")


@app.route("/favicon.ico")
def favicon():
    """Serves the SVG favicon to satisfy default browser requests and avoid 404 log noise."""
    return send_from_directory(
        os.path.join(app.root_path, "static"),
        "favicon.svg",
        mimetype="image/svg+xml"
    )


@app.route("/robots.txt")
def robots_txt():
    """Directs search engine crawlers to public pages and blocks private client reports."""
    site_base_url = os.getenv("SITE_BASE_URL", "https://seraguard.co.ke").strip().rstrip("/")
    lines = [
        "User-agent: *",
        "Allow: /",
        "Disallow: /report/",
        "Disallow: /download/",
        "Disallow: /api/",
        "Disallow: /simulate-payment/",
        "Disallow: /mock-pay/",
        "Disallow: /health",
        "",
        f"Sitemap: {site_base_url}/sitemap.xml",
        "",
    ]
    return Response("\n".join(lines), mimetype="text/plain; charset=utf-8")


@app.route("/sitemap.xml")
def sitemap_xml():
    """Generates XML sitemap for all public indexable pages with real template modification dates."""
    site_base_url = os.getenv("SITE_BASE_URL", "https://seraguard.co.ke").strip().rstrip("/")
    templates_dir = os.path.join(app.root_path, "templates")

    def template_lastmod(filename: str) -> str:
        full_path = os.path.join(templates_dir, filename)
        try:
            ts = os.path.getmtime(full_path)
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except OSError:
            return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    pages = [
        ("/", "index.html", "weekly", "1.0"),
        ("/odpc-compliance-checklist", "odpc_checklist.html", "monthly", "0.9"),
        ("/privacy-policy-generator-kenya", "privacy_generator_kenya.html", "monthly", "0.9"),
        ("/odpc-fines-and-penalties", "odpc_penalties.html", "monthly", "0.9"),
        ("/dpo-requirements-kenya", "dpo_requirements.html", "monthly", "0.9"),
        ("/privacy-policy", "privacy_policy.html", "yearly", "0.3"),
        ("/terms", "terms.html", "yearly", "0.3"),
    ]
    url_entries = "\n".join(
        f"  <url>\n"
        f"    <loc>{site_base_url}{path}</loc>\n"
        f"    <lastmod>{template_lastmod(tpl)}</lastmod>\n"
        f"    <changefreq>{freq}</changefreq>\n"
        f"    <priority>{prio}</priority>\n"
        f"  </url>"
        for path, tpl, freq, prio in pages
    )
    xml_body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{url_entries}\n"
        "</urlset>\n"
    )
    return Response(xml_body, mimetype="application/xml; charset=utf-8")


@app.route("/health")
def health_check():
    """Health check endpoint verifying application and database readiness."""
    db_ok = test_connection()
    return jsonify({
        "status": "healthy" if db_ok else "database_degraded",
        "database_connected": db_ok,
        "service": "SeraGuard - Kenyan ODPC Compliance Auditor SaaS",
        "version": "1.1.0"
    }), (200 if db_ok else 503)


# -------------------------------------------------------------------------
# Application Initialization
# -------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "0").strip().lower() in ["1", "true", "yes"]
    print(f"\n🇰🇪 Starting SeraGuard - Kenyan ODPC Compliance Auditor on port {port} (Debug: {debug_mode})...\n")
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
