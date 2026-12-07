"""
Transactional Email Service (Resend).
Sends automated M-Pesa payment receipts and unlocked ODPC-compliant Privacy Policy PDFs.
"""

import os
import html
import base64
import logging
from typing import Optional

import resend

logger = logging.getLogger(__name__)

SENDER_ADDRESS = "SeraGuard <support@seraguard.co.ke>"


def send_payment_receipt(
    to_email: str,
    entity_name: str,
    audit_id: str,
    mpesa_receipt: str,
    amount_kes: int,
    report_url: str,
    pdf_bytes: Optional[bytes] = None,
) -> bool:
    """
    Sends an HTML M-Pesa payment receipt via Resend, optionally attaching
    the unlocked ODPC-compliant Privacy Policy PDF.

    Returns:
        True if Resend accepted the email, False otherwise.
    """
    api_key = os.getenv("RESEND_API_KEY", "").strip()
    recipient = (to_email or "").strip()

    if not api_key:
        logger.warning("RESEND_API_KEY not configured; skipping email receipt for audit %s.", audit_id)
        return False
    if not recipient:
        logger.info("No customer_email recorded for audit %s; skipping email receipt.", audit_id)
        return False

    resend.api_key = api_key

    amount_formatted = f"KES {int(round(float(amount_kes))):,}"
    safe_entity = html.escape(entity_name or "Your Organization")
    safe_receipt = html.escape(mpesa_receipt or "Confirmed")
    safe_audit_id = html.escape(str(audit_id))
    safe_url = html.escape(report_url or f"https://seraguard.co.ke/report/{audit_id}", quote=True)

    attachment_note = (
        "<p style='font-size:13px;color:#334155;margin:16px 0 0;'>"
        "Your tailored ODPC-compliant Privacy Policy PDF (<strong>SeraGuard_ODPC_Policy.pdf</strong>) "
        "is attached to this email for your records."
        "</p>"
        if pdf_bytes
        else ""
    )

    html_body = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;max-width:600px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;overflow:hidden;">
      <div style="height:4px;background:linear-gradient(90deg,#000000 0%,#990000 35%,#006600 70%,#006600 100%);"></div>
      <div style="background:#0f172a;padding:24px 28px;color:#ffffff;">
        <div style="font-size:18px;font-weight:800;letter-spacing:-0.01em;">SeraGuard <span style="font-size:11px;background:#065f46;color:#a7f3d0;padding:2px 8px;border-radius:999px;vertical-align:middle;margin-left:6px;">KENYA</span></div>
        <div style="font-size:13px;color:#94a3b8;margin-top:4px;">Lipa Na M-Pesa Payment Receipt &amp; Compliance Report Unlocked</div>
      </div>
      <div style="padding:28px;">
        <p style="font-size:15px;color:#0f172a;margin:0 0 16px;">Asante! Your M-Pesa payment has been confirmed and your full ODPC compliance report is now unlocked.</p>
        <table style="width:100%;border-collapse:collapse;font-size:13px;margin:16px 0;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;">
          <tr>
            <td style="padding:10px 14px;color:#64748b;border-bottom:1px solid #e2e8f0;">Organization / Website Audited</td>
            <td style="padding:10px 14px;color:#0f172a;font-weight:700;text-align:right;border-bottom:1px solid #e2e8f0;">{safe_entity}</td>
          </tr>
          <tr>
            <td style="padding:10px 14px;color:#64748b;border-bottom:1px solid #e2e8f0;">Amount Paid</td>
            <td style="padding:10px 14px;color:#047857;font-weight:800;text-align:right;border-bottom:1px solid #e2e8f0;">{amount_formatted}</td>
          </tr>
          <tr>
            <td style="padding:10px 14px;color:#64748b;border-bottom:1px solid #e2e8f0;">M-Pesa Receipt Number</td>
            <td style="padding:10px 14px;color:#0f172a;font-weight:700;font-family:monospace;text-align:right;border-bottom:1px solid #e2e8f0;">{safe_receipt}</td>
          </tr>
          <tr>
            <td style="padding:10px 14px;color:#64748b;">Audit ID</td>
            <td style="padding:10px 14px;color:#334155;font-family:monospace;font-size:12px;text-align:right;">{safe_audit_id}</td>
          </tr>
        </table>
        <div style="text-align:center;margin:24px 0 8px;">
          <a href="{safe_url}" style="display:inline-block;background:#047857;color:#ffffff;text-decoration:none;font-weight:700;font-size:14px;padding:12px 24px;border-radius:10px;">View Unlocked Compliance Report</a>
        </div>
        {attachment_note}
        <p style="font-size:12px;color:#64748b;margin:24px 0 0;border-top:1px solid #e2e8f0;padding-top:16px;">
          Need help? Reply to <a href="mailto:support@seraguard.co.ke" style="color:#047857;">support@seraguard.co.ke</a>.<br>
          SeraGuard &bull; P.O. Box 181-00517, Police Dog Unit Road, Lang'ata, Nairobi, Kenya.
        </p>
      </div>
    </div>
    """

    params = {
        "from": SENDER_ADDRESS,
        "to": [recipient],
        "subject": f"SeraGuard Payment Receipt ({mpesa_receipt or 'Confirmed'}) — {entity_name or 'Compliance Report'}",
        "html": html_body,
    }

    if pdf_bytes:
        params["attachments"] = [
            {
                "filename": "SeraGuard_ODPC_Policy.pdf",
                "content": base64.b64encode(pdf_bytes).decode("ascii"),
            }
        ]

    resp = resend.Emails.send(params)
    logger.info("Sent Resend payment receipt to %s for audit %s (Receipt: %s, Response: %s)", recipient, audit_id, mpesa_receipt, resp)
    return True
