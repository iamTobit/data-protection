"""
Generates the Comprehensive Technical Audit & Key Learnings PDF for SeraGuard.
"""

import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def create_audit_pdf(output_path: str):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    # Custom styles
    primary_color = colors.HexColor("#065f46")   # Emerald 800
    accent_color = colors.HexColor("#10b981")    # Emerald 500
    dark_neutral = colors.HexColor("#111827")    # Gray 900
    body_color = colors.HexColor("#374151")      # Gray 700
    muted_color = colors.HexColor("#6b7280")     # Gray 500
    box_bg = colors.HexColor("#f8fafc")          # Slate 50
    box_border = colors.HexColor("#e2e8f0")      # Slate 200

    title_style = ParagraphStyle(
        "AuditTitle",
        parent=styles["Heading1"],
        fontSize=20,
        leading=24,
        textColor=primary_color,
        fontName="Helvetica-Bold",
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        "AuditSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=muted_color,
        fontName="Helvetica",
        spaceAfter=12
    )

    h1_style = ParagraphStyle(
        "Heading1Custom",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=primary_color,
        fontName="Helvetica-Bold",
        spaceBefore=14,
        spaceAfter=6
    )

    h2_style = ParagraphStyle(
        "Heading2Custom",
        parent=styles["Heading3"],
        fontSize=11,
        leading=15,
        textColor=dark_neutral,
        fontName="Helvetica-Bold",
        spaceBefore=8,
        spaceAfter=4
    )

    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=9,
        leading=13.5,
        textColor=body_color,
        fontName="Helvetica",
        spaceAfter=5
    )

    bullet_style = ParagraphStyle(
        "BulletCustom",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=13,
        textColor=body_color,
        fontName="Helvetica",
        leftIndent=14,
        spaceAfter=3
    )

    learning_box_style = ParagraphStyle(
        "LearningBoxText",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12.5,
        textColor=colors.HexColor("#064e3b"),
        fontName="Helvetica"
    )

    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
        fontName="Helvetica-Bold"
    )

    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=8,
        leading=11.5,
        textColor=body_color,
        fontName="Helvetica"
    )

    story = []

    # Title & Metadata Banner
    story.append(Paragraph("SeraGuard — Technical Audit & Post-Mortem Analysis", title_style))
    story.append(Paragraph("A Deep Dive into Production Engineering Problems, Root-Cause Fixes, and Key Architectural Learnings", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=primary_color, spaceBefore=2, spaceAfter=10))

    # Document Details Box
    doc_meta_data = [
        [
            Paragraph("<b>Platform:</b> SeraGuard SaaS (Kenya ODPC Compliance)", table_cell_style),
            Paragraph("<b>Author / Lead:</b> Fidel Kipkoech", table_cell_style),
        ],
        [
            Paragraph("<b>Date of Audit:</b> November 30, 2026", table_cell_style),
            Paragraph("<b>Scope:</b> LLM Gateways, RAG Classifier, Daraja M-Pesa, Legal Clickwrap", table_cell_style)
        ]
    ]
    meta_table = Table(doc_meta_data, colWidths=[270, 260])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Executive Overview
    story.append(Paragraph("Executive Summary", h1_style))
    story.append(Paragraph(
        "This audit consolidates all technical obstacles encountered during the development, regulatory tuning, "
        "and production readiness of <b>SeraGuard</b> (the Data Protection Act 2019 compliance auditor). It details the "
        "underlying root causes, step-by-step engineering resolutions, and essential lessons learned across six core pillars: "
        "LLM reasoning budgets, domain-specific sector classification, centralized configuration, enforceable clickwrap legal protection, "
        "asset routing, and Safaricom Daraja M-Pesa STK Push payment architecture.",
        body_style
    ))
    story.append(Spacer(1, 8))

    # ---------------------------------------------------------
    # PILLAR 1: LLM Reasoning & Gateway Resilience
    # ---------------------------------------------------------
    story.append(Paragraph("1. LLM Inference, Reasoning Tokens & Gateway Failover", h1_style))
    story.append(Paragraph(
        "<b>The Problem:</b> When running statutory audits with <code>openai/gpt-oss-120b</code> and other reasoning models, "
        "audits periodically truncated output JSON midway through parsing. Furthermore, gateway logs misreported JSON parsing errors "
        "as network timeouts (<i>'timed out after 15s'</i>), obscuring the true issue. High-demand traffic also resulted in slow document analysis.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Root Cause:</b> Deep reasoning models spend internal tokens on their hidden <code>&lt;think&gt;</code> chain. When "
        "<code>max_tokens</code> is set too low (e.g. 2,048 or 4,096), internal reasoning depletes the budget before the final JSON payload "
        "can complete. Additionally, generic <code>except Exception</code> blocks in the gateway caught <code>JSONDecodeError</code> and "
        "erroneously assumed the provider timed out.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The Solution:</b> Increased reasoning model <code>max_tokens</code> to 8,192 so reasoning and structured output co-exist comfortably. "
        "Differentiated exception logging: true <code>requests.Timeout</code> errors log as network timeouts, while schema or truncation "
        "issues log as <code>JSON parse/truncation error</code>. Reconfigured the model hierarchy to position <code>gemini-3.5-flash-lite</code> "
        "as the primary engine for sub-5-second large-document audits, with automatic failover to <code>gemini-3.5-flash</code> and <code>gpt-oss-120b</code>.",
        body_style
    ))
    
    # Learning Callout 1
    p1_box = [
        [Paragraph("<b>Key Learning:</b> Reasoning models require separate consideration for reasoning budgets vs. generation budgets. Never lump <code>JSONDecodeError</code> into a timeout fallback—always preserve the exact exception type so truncation can be diagnosed immediately.", learning_box_style)]
    ]
    t1 = Table(p1_box, colWidths=[530])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ('BOX', (0, 0), (-1, -1), 1, accent_color),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t1)
    story.append(Spacer(1, 10))

    # ---------------------------------------------------------
    # PILLAR 2: Sector Classification & Entity Sanitization
    # ---------------------------------------------------------
    story.append(Paragraph("2. Sector Classification & Statutory Rule Routing (KDPA Section 33)", h1_style))
    story.append(Paragraph(
        "<b>The Problem:</b> Two issues impacted organizational classification: (1) Extracted PDF header entity names contained raw newline characters "
        "(e.g., <code>'Equity Afya \\nLimited'</code>), generating ugly audit logs. (2) Healthcare subsidiaries of banking conglomerates (such as "
        "Equity Afya) were misclassified as <code>[fintech]</code> instead of <code>[healthcare]</code> because parent-brand keywords evaluated first. "
        "Furthermore, organizations processing minors' data were defaulting to <code>[general]</code> rather than triggering Section 33 children's safeguards.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Root Cause:</b> Keyword evaluation priority lacked hierarchy: generic brand terms (like <i>'equity'</i>) matched before operational activity "
        "terms (<i>'afya'</i>, <i>'clinic'</i>, <i>'hospital'</i>). In addition, raw extracted text from PDF streams was not stripped of internal line wraps.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The Solution:</b> Sanitized extracted organization names using <code>re.sub(r'\\s+', ' ', name).strip()</code>. Reordered keyword priority rules "
        "so specialized healthcare keywords evaluate ahead of generic corporate brands. Added dedicated Section 33 triggers (<i>'children'</i>, <i>'child'</i>, "
        "<i>'youth'</i>, <i>'pediatric'</i>) so child data protection rules are strictly audited.",
        body_style
    ))
    
    # Learning Callout 2
    p2_box = [
        [Paragraph("<b>Key Learning:</b> In statutory compliance classification, operational context (what personal data is handled, e.g., patient health data or children's records) must always take precedence over conglomerate brand identity (e.g., holding company bank names).", learning_box_style)]
    ]
    t2 = Table(p2_box, colWidths=[530])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ('BOX', (0, 0), (-1, -1), 1, accent_color),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t2)
    story.append(Spacer(1, 10))

    # ---------------------------------------------------------
    # PILLAR 3: Central Dynamic Context & Phone Formatting
    # ---------------------------------------------------------
    story.append(Paragraph("3. Central Dynamic Configuration & Kenyan Telephony Standards", h1_style))
    story.append(Paragraph(
        "<b>The Problem:</b> Hardcoded support phone numbers and pricing (<code>+254 720 467 087</code> and <code>KES 1,000</code>) were scattered "
        "across multiple Jinja templates (<code>base.html</code>, <code>report.html</code>, <code>terms.html</code>, <code>privacy_policy.html</code>). "
        "Updating the support line to <code>0185376644</code> or testing 1 bob required manually editing dozens of template lines.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The Solution:</b> Implemented a centralized Flask context processor (<code>inject_support_info()</code>) in <code>app.py</code>. "
        "It reads <code>SUPPORT_PHONE</code> and <code>REPORT_UNLOCK_PRICE_KES</code> from the environment and automatically supplies: "
        "<code>support_phone_raw</code> (<code>0185376644</code>), <code>support_phone_formatted</code> (<code>+254 185 376 644</code>), "
        "<code>support_phone_wa</code> (<code>254185376644</code> for direct WhatsApp chat links with pre-filled audit IDs), and dynamic "
        "<code>report_price_formatted</code>.",
        body_style
    ))
    
    # Learning Callout 3
    p3_box = [
        [Paragraph("<b>Key Learning:</b> Global Flask context processors eliminate template fragmentation. Kenyan phone numbers starting with '01' and '07' normalize cleanly into E.164 and WhatsApp formats when stripped and prepended with '254'.", learning_box_style)]
    ]
    t3 = Table(p3_box, colWidths=[530])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ('BOX', (0, 0), (-1, -1), 1, accent_color),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t3)
    story.append(Spacer(1, 10))

    # ---------------------------------------------------------
    # PILLAR 4: Legal Protection, Clickwrap & Liability Caps
    # ---------------------------------------------------------
    story.append(Paragraph("4. Legal Tech Insulation: Advocates Act, Liability Caps & Enforceable Clickwrap", h1_style))
    story.append(Paragraph(
        "<b>The Problem:</b> Because SeraGuard provides automated policy drafting and statutory audits, it faced two major regulatory risks under Kenyan law: "
        "(1) Criminal exposure under the <i>Advocates Act (Cap 16)</i> if users mistake software tools for formal legal representation. "
        "(2) Exposure to administrative fines under Section 63 of the KDPA (up to KES 5M) if a client claims that adopting an automated draft "
        "absolved them of internal security obligations.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The Solution:</b> "
        "<br/>&bull; <b>The 'Front Door' Doctrine:</b> Codified in <code>terms.html</code> that a Privacy Policy is only the public-facing 'front door'—true "
        "compliance requires internal technical, operational, and organizational safeguards (72-hour breach notices, consent registries, ODPC filing). "
        "<br/>&bull; <b>Advocates Act Safe Harbor:</b> Formally stated that SeraGuard is a software platform, not a law firm, requiring clients to review "
        "policies with their appointed DPO or an Advocate of the High Court of Kenya. "
        "<br/>&bull; <b>Liability Cap & No-Refunds:</b> Capped aggregate legal liability strictly to the fee paid (KES 1,000) and established that digital "
        "deliverables are non-refundable once unlocked. "
        "<br/>&bull; <b>Dual-Layer Clickwrap:</b> Added a required agreement checkbox above the checkout button that blocks payment client-side and is "
        "validated server-side (<code>accepted_terms: true</code>) to prevent API bypass. "
        "<br/>&bull; <b>Stamped PDF Disclaimer:</b> Injected a permanent statutory disclaimer callout and running canvas footer on every generated policy PDF.",
        body_style
    ))
    
    # Learning Callout 4
    p4_box = [
        [Paragraph("<b>Key Learning:</b> Software tools operating in regulated legal domains must strictly enforce clickwrap consent and explicitly cap liability to the purchase price. Never rely solely on front-end checkbox disabling—always validate acceptance on the backend route.", learning_box_style)]
    ]
    t4 = Table(p4_box, colWidths=[530])
    t4.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ('BOX', (0, 0), (-1, -1), 1, accent_color),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t4)
    story.append(Spacer(1, 10))

    # ---------------------------------------------------------
    # PILLAR 5: Favicon & Production Clean Routing
    # ---------------------------------------------------------
    story.append(Paragraph("5. Brand Identity & Production Zero-404 Asset Routing", h1_style))
    story.append(Paragraph(
        "<b>The Problem:</b> Default browser requests to <code>/favicon.ico</code> produced continuous 404 errors in Railway production logs. "
        "In addition, standard raster <code>.ico</code> files appeared blurry on Retina/4K displays.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The Solution:</b> Authored an ultra-crisp vector SVG favicon (<code>static/favicon.svg</code>) mirroring SeraGuard's emerald brand identity "
        "(<code>#047857</code>) with an integrated verification shield. Added a dedicated route in <code>app.py</code>: "
        "<code>@app.route('/favicon.ico')</code> serving <code>favicon.svg</code> with <code>mimetype='image/svg+xml'</code>, instantly eliminating all 404 log pollution.",
        body_style
    ))
    story.append(Spacer(1, 10))

    # ---------------------------------------------------------
    # PILLAR 6: Safaricom Daraja STK Push (The Masterclass)
    # ---------------------------------------------------------
    story.append(Paragraph("6. Safaricom Daraja M-Pesa STK Push: The Buy Goods vs. Paybill Architecture", h1_style))
    story.append(Paragraph(
        "<b>The Problem:</b> When initiating live M-Pesa STK Push prompts on production, the user's phone never received the prompt. "
        "Daraja's initial HTTP response was <code>ResponseCode: '0' ('Success. Request accepted for processing')</code>, leading the system "
        "to falsely assume the push had reached the handset.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Live Deep Investigation:</b> Executing live status queries via <code>/mpesa/stkpushquery/v1/query</code> against Safaricom's core switch "
        "revealed the hidden truth: "
        "<br/>&bull; Under Paybill mode (<code>CustomerPayBillOnline</code> with <code>1502198</code>): Safaricom aborted with <b>ResultCode 2029 ('Failed due to an unresolved reason type')</b>. "
        "<br/>&bull; Under Buy Goods mode (<code>CustomerBuyGoodsOnline</code> with <code>BusinessShortCode = PartyB = 1502198</code>): Safaricom rejected with <b>ResultCode 2002 ('The Agent number and Store number entered do not match')</b>.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The Breakthrough:</b> In Safaricom M-Pesa, <b>Till Numbers (Buy Goods)</b> and <b>Paybills</b> have entirely different parameter topologies. "
        "For Lipa Na M-Pesa Buy Goods: "
        "<br/>1. <b>Store Number (Head Office Shortcode):</b> <code>1502198</code> — used as <code>BusinessShortCode</code> and used to calculate the Password. "
        "<br/>2. <b>Till Number (Agent Number):</b> <code>1975324</code> — used as <code>PartyB</code> where the customer's funds land. "
        "<br/>3. <b>TransactionType:</b> Must strictly be <code>'CustomerBuyGoodsOnline'</code>.",
        body_style
    ))
    story.append(Spacer(1, 4))

    # Comparison Table
    table_data = [
        [
            Paragraph("Parameter", table_header_style),
            Paragraph("Paybill Topology", table_header_style),
            Paragraph("Buy Goods (Till) Topology — SeraGuard Solution", table_header_style)
        ],
        [
            Paragraph("<b>TransactionType</b>", table_cell_style),
            Paragraph("CustomerPayBillOnline", table_cell_style),
            Paragraph("<b>CustomerBuyGoodsOnline</b>", table_cell_style)
        ],
        [
            Paragraph("<b>BusinessShortCode</b>", table_cell_style),
            Paragraph("Paybill Number", table_cell_style),
            Paragraph("<b>Store Number</b> (1502198)", table_cell_style)
        ],
        [
            Paragraph("<b>PartyB</b>", table_cell_style),
            Paragraph("Paybill Number", table_cell_style),
            Paragraph("<b>Till Number</b> (1975324)", table_cell_style)
        ],
        [
            Paragraph("<b>Password Generation</b>", table_cell_style),
            Paragraph("Base64(Paybill + Passkey + TS)", table_cell_style),
            Paragraph("<b>Base64(StoreNumber + Passkey + TS)</b>", table_cell_style)
        ]
    ]
    stk_table = Table(table_data, colWidths=[120, 190, 220])
    stk_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('BOX', (0, 0), (-1, -1), 0.5, box_border),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, box_border),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(stk_table)
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Live Proof of Fix:</b> Upon implementing this structure in <code>services/mpesa.py</code>, the live test to <code>0185376644</code> for KES 1 "
        "immediately prompted the phone with <b>ResultCode 4999 ('Transaction still under processing')</b>. Once the PIN was entered, the query confirmed "
        "<b>ResultCode 0: 'The service request is processed successfully.'</b>",
        body_style
    ))
    
    # Learning Callout 6
    p6_box = [
        [Paragraph("<b>Key Learning:</b> In Safaricom Daraja, an initial HTTP 200 / ResponseCode 0 does NOT mean the phone rang—it only confirms the request entered Safaricom's message broker. Real delivery depends on exact Store Number vs. Till Number mapping. For Buy Goods, the Store Number encrypts the password and serves as BusinessShortCode, while the Till Number receives the funds as PartyB.", learning_box_style)]
    ]
    t6 = Table(p6_box, colWidths=[530])
    t6.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ('BOX', (0, 0), (-1, -1), 1, accent_color),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t6)
    story.append(Spacer(1, 14))

    # ---------------------------------------------------------
    # Comprehensive Takeaways Summary
    # ---------------------------------------------------------
    story.append(Paragraph("7. Strategic Engineering Takeaways (What I Learned)", h1_style))
    story.append(Paragraph(
        "<b>1. Diagnostic Discipline:</b> Never assume a third-party gateway failed where it looks like it did. "
        "Querying the Daraja STK Query API turned a vague 'phone didn't ring' symptom into an exact, actionable error code (2002 Agent/Store mismatch).<br/>"
        "<b>2. Multi-Layer Compliance Design:</b> Software in legal compliance cannot rely solely on textual generation. "
        "It requires statutory defense-in-depth: clickwrap consent, clear liability caps, dynamic contact attribution, and permanent document watermarking.<br/>"
        "<b>3. Dynamic Configuration Resilience:</b> Hardcoding environment variables in templates or caching them at module import creates silent test failures. "
        "Context processors and runtime configuration getters ensure seamless transitions between development sandbox and live production.<br/>"
        "<b>4. Regression Rigor:</b> Across all changes, maintaining a 100% passing test suite (58 unit tests) guaranteed that optimizations to LLM inference, "
        "telephony, and M-Pesa never broke legacy audit functionality.",
        body_style
    ))
    story.append(Spacer(1, 12))

    # Concluding Sign-off Callout
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1"), spaceBefore=8, spaceAfter=8))
    signoff_text = (
        "<b>Certified Engineering Audit:</b> Compiled and verified for <b>SeraGuard</b> (https://seraguard.co.ke). "
        "All 58 unit tests passing. Production Daraja M-Pesa STK Push fully verified on live Safaricom network."
    )
    story.append(Paragraph(signoff_text, ParagraphStyle("Signoff", parent=styles["Normal"], fontSize=8, leading=11, textColor=muted_color)))

    # Canvas Page Footer Function
    def _draw_page_footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(muted_color)
        canvas.setStrokeColor(colors.HexColor("#e2e8f0"))
        canvas.setLineWidth(0.5)
        canvas.line(40, 30, document.pagesize[0] - 40, 30)
        footer_left = "SeraGuard Engineering Audit & Post-Mortem Report • Technical Documentation"
        canvas.drawString(40, 20, footer_left)
        canvas.drawRightString(document.pagesize[0] - 40, 20, f"Page {canvas.getPageNumber()}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    print(f"Audit PDF successfully generated at: {output_path}")

if __name__ == "__main__":
    out_file = os.path.abspath("SeraGuard_Engineering_Audit_and_Key_Learnings.pdf")
    create_audit_pdf(out_file)
