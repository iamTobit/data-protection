# SeraGuard — Product & Revenue Expansion Roadmap (Kenya Legal-Tech)

> [!IMPORTANT]
> **Current Operating Rule (Code Freeze):** Core engineering is frozen while completing university coursework and exams. Focus **100%** on landing the first **10 paying ODPC Privacy Policy customers** (**KES 2,000** via M-Pesa) using the live production stack on Railway (`seraguard.co.ke`).

---

## Phase 1: Current Core — ODPC Website Compliance & Policy Generator (`LIVE`)

**Target Audience:** Kenyan SMEs, e-commerce stores, private clinics, academies/schools, SACCOs, law firms, and freelance web developers.

**Core Offer:** Free ~5-second ODPC risk scan + 1 unlocked statutory violation → **KES 2,000 Lipa Na M-Pesa** unlock for the full 10-pillar statutory gap analysis, an 11-section sector-tailored replacement Privacy Policy (PDF & TXT), and an automated Resend email receipt with the PDF attached.

### Already Shipped & Live in Production
- [x] **4-in-1 Compliance & Drafting Engine:** `Scan URL` (with automatic `/privacy` & `/data-privacy-statement` discovery plus graceful homepage fallback for missing/404/blank policies), `Upload File` (`.pdf`, `.docx`, `.txt`), `Paste Text`, and `Generate New Policy` from scratch.
- [x] **Kenyan Law-Firm-Audited RAG Corpus (`legal_chunks`):** 28 embedded 384d (`BAAI/bge-small-en-v1.5`) statutory provisions spanning the Constitution of Kenya (Art. 31(c)–(d)), DPA 2019 (Secs. 24–73), General Regulations 2021 (Regs. 9–19, Part VII Regs. 40–48), Complaints Handling Regulations (Reg. 4), Tax Procedures Act (Sec. 23(1)), and Computer Misuse & Cybercrimes Act (Secs. 16 & 40).
- [x] **Resilient Cross-Provider LLM Gateway:** `#1 gemini-3.5-flash-lite` → `#2 openai/gpt-oss-120b` (`reasoning_effort="medium"`) → `#3 llama-3.3-70b-versatile` → `#4 openai/gpt-oss-20b` → `#5 llama-3.1-8b-instant` → 15s fallback Gemini models, with instant `413` / `503` / timeout failover.
- [x] **Live Safaricom M-Pesa Buy Goods Till + Non-Blocking Email Delivery:** Daraja STK Push (`CustomerBuyGoodsOnline`), instant `200 OK` callback unlocking, and background-thread Resend HTML receipts with `SeraGuard_ODPC_Policy.pdf` attached.
- [x] **Kenyan Organic SEO Engine:** 7 indexed public pages (`/`, 4 high-intent Kenyan ODPC guides, `/privacy-policy`, `/terms`), accurate `/sitemap.xml`, `/robots.txt`, JSON-LD (`Organization`, `SoftwareApplication`, `FAQPage`), and branded Open Graph previews.

### Commercial Milestones Before Starting Phase 2
- [ ] Close the first **10 paying customers** (**KES 20,000** initial validated revenue).
- [ ] Collect **3–5 real customer/partner testimonials** for the `seraguard.co.ke` landing page.
- [ ] Launch **bulk credit packs** for Kenyan freelance web developers & GRC advisors (e.g., **5 policies for KES 7,500**).

---

## Phase 2: "Before-You-Sign" Consumer & SME Contract Scanner (`Post-Exams`)

**Why It Wins:** Everyday Kenyans sign high-stakes leases, job offers, plot sale agreements, and loan contracts without paying **KES 15,000+** in upfront legal fees. This vertical reuses **~80%** of SeraGuard's existing Supabase pgvector RAG, M-Pesa STK Push, Resend email delivery, and ReportLab PDF pipeline.

**Pricing Model:** Impulse-buy micro-pricing (**KES 500 – KES 1,500** per contract scan via M-Pesa).

### Technical Upgrade (Multimodal Vision + Contract RAG)
- **Multimodal Ingestion:** Allow users to snap phone photos of printed pages or upload scanned PDFs → parse handwriting, stamps, and tables via `gemini-3.5-flash-lite` (Multimodal) or Llama Vision.
- **New Supabase RAG Corpus (`legal_chunks_contracts`):**

| Contract Category | Kenyan Statutory Backbone | High-Impact Traps Flagged |
|---|---|---|
| **1. Tenancy & Commercial Leases** | Rent Restriction Act; Landlord & Tenant (Shops, Hotels & Catering Establishments) Act | Illegal deposit forfeitures, arbitrary rent hikes, unlawful eviction notice periods |
| **2. Employment & Internship Contracts** | Employment Act, 2007 | Unpaid probation traps, unlawful salary deductions, illegal termination clauses, overbroad non-competes |
| **3. Land / Plot Sale Agreements** | Land Registration Act; Matrimonial Property Act | Missing spousal consent clauses, one-sided deposit forfeiture, missing completion timelines |
| **4. Digital & SACCO Loan Terms** | CBK Digital Credit Providers Regulations; Consumer Protection Act, 2012 | Hidden compound penalties, unlawful debt-shaming or contact-scraping permissions |

- **Deliverable Output:** Plain-English **"Red-Flag Traps"** breakdown + a downloadable **Negotiation Redline PDF** containing exact counter-wording to request before signing.

---

## Phase 3: WhatsApp-First Compliance & Contract Bot

**Why It Wins in Kenya:** Kenyan SME owners, landlords, and tenants live inside WhatsApp rather than web browsers. Forwarding a URL, PDF, or phone photo directly in chat eliminates onboarding friction.

### End-to-End Chat Workflow
1. User forwards a website URL, Privacy Policy PDF, or contract photo to SeraGuard's official **WhatsApp Cloud API** number.
2. SeraGuard replies in chat with the **Compliance / Risk Score** + **1 free critical trap or statutory violation**.
3. User replies **`UNLOCK`** → receives an instant **M-Pesa STK Push** prompt on their phone → receives the full unlocked report & PDF directly inside WhatsApp.

---

## Phase 4: B2B Recurring Revenue & Institutional Suites

| Product Line | Pricing Model | Scope & Value Delivered |
|---|---|---|
| **1. Quarterly Website Watchdog** | **KES 3,500 – 5,000 / year** | Automated cron re-scans customer websites every 90 days and sends WhatsApp/email alerts if tracking pixels change or privacy links break. |
| **2. Internal ODPC Compliance Kit** | **KES 5,000 – 7,500 one-off** | Auto-generates internal documents required during ODPC inspections: CCTV Surveillance Notices, Employee Privacy Notices, Vendor Data Processing Agreements (DPAs), and Data Breach Incident Registers. |
| **3. Embeddable ODPC Cookie Consent Banner** | **KES 1,000 / month** | Lightweight `<script>` tag for Kenyan websites displaying an ODPC-compliant opt-in cookie banner and logging user consent timestamps in Supabase. |
| **4. Law Firm & GRC White-Label Portal** | **Custom / Bulk Seats** | Custom letterhead/logo PDF exports, client workspace management, and discounted bulk credit packs for Kenyan Advocates and compliance consultants. |

---

## Regulatory Guardrail (Active Across All Phases)

> [!CAUTION]
> **Advocates Act (Cap 16, Laws of Kenya) Boundary:** Always maintain clear statutory disclaimers across every report, web page, email receipt, and WhatsApp reply stating that **SeraGuard is an AI-assisted statutory readiness and drafting software tool—not a law firm**—and partner with licensed Kenyan Advocates for warm referrals whenever users require formal legal representation or dispute resolution.
