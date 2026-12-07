#!/usr/bin/env python3
"""
One-off idempotent migration script to insert and embed missing Kenyan statutory
provisions from legal opinion feedback into Supabase `legal_chunks` using
BAAI/bge-small-en-v1.5 (384 dimensions).
"""

import os
import sys
import json
import logging
from typing import List, Dict, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from sentence_transformers import SentenceTransformer
from database.connection import get_db_connection

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger("migrate_legal_chunks")

STATUTORY_CHUNKS: List[Dict[str, Any]] = [
    {
        "act_title": "Constitution of Kenya, 2010",
        "section_ref": "Article 31(c) & (d)",
        "citation": "Constitution of Kenya, 2010, Article 31(c) & (d)",
        "content": (
            "Guarantees every person the right to privacy, including the right not to have information "
            "relating to their family or private affairs unnecessarily required or revealed, or the privacy "
            "of their communication infringed. Forms the constitutional bedrock for Data Minimisation under "
            "Section 25(d) of the Data Protection Act, 2019."
        ),
        "metadata": {"topic": "constitutional_privacy", "source": "Constitution of Kenya 2010", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection Act, 2019",
        "section_ref": "Section 25",
        "citation": "Kenya Data Protection Act, 2019, Section 25",
        "content": (
            "Mandates the 8 data protection principles: privacy rights (25a), lawful/fair/transparent processing (25b), "
            "purpose limitation (25c), data minimisation—adequate, relevant, limited to what is necessary (25d), "
            "family/private affairs explanation (25e), accuracy and prompt rectification/erasure (25f), "
            "storage limitation (25g), and cross-border transfer safeguards (25h)."
        ),
        "metadata": {"topic": "principles", "source": "DPA 2019", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection Act, 2019",
        "section_ref": "Section 29",
        "citation": "Kenya Data Protection Act, 2019, Section 29",
        "content": (
            "Duty to notify data subjects before collecting personal data of their statutory rights (29a), "
            "the fact and purpose of collection (29b-c), third-party recipients (29d), safeguards for "
            "cross-border transfers (29e), and the right to lodge complaints with the ODPC (29f)."
        ),
        "metadata": {"topic": "duty_to_notify", "source": "DPA 2019", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection Act, 2019",
        "section_ref": "Section 38",
        "citation": "Kenya Data Protection Act, 2019, Section 38",
        "content": (
            "Grants data subjects the statutory right to data portability—receiving their personal data in a "
            "structured, commonly used, and machine-readable format and transmitting it to another data controller "
            "without hindrance. Operationalized by Regulation 13 (30-day fulfillment timeline)."
        ),
        "metadata": {"topic": "data_portability", "source": "DPA 2019", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection Act, 2019",
        "section_ref": "Section 56",
        "citation": "Kenya Data Protection Act, 2019, Section 56",
        "content": (
            "Grants any data subject aggrieved by a decision or violation under the Act the statutory right to "
            "lodge a formal complaint with the Office of the Data Protection Commissioner (ODPC). Must be "
            "disclosed in privacy notices alongside official ODPC contact channels."
        ),
        "metadata": {"topic": "odpc_complaints", "source": "DPA 2019", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection Act, 2019",
        "section_ref": "Sections 65, 72 & 73",
        "citation": "Kenya Data Protection Act, 2019, Sections 65, 72 & 73",
        "content": (
            "Beyond administrative fines under Sections 62-63 (up to KES 5,000,000 or 1% of annual turnover), "
            "Section 65 entitles affected data subjects to direct civil compensation for material or non-material "
            "damage. Sections 72 and 73 impose criminal penalties up to KES 3,000,000, up to 10 years imprisonment, "
            "or both, including personal liability for corporate directors and officers."
        ),
        "metadata": {"topic": "civil_criminal_liability", "source": "DPA 2019", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection (General) Regulations, 2021",
        "section_ref": "Regulations 9-12",
        "citation": "Data Protection (General) Regulations, 2021, Regulations 9-12",
        "content": (
            "Establishes strict statutory fulfillment timelines for data subject rights: Regulation 9 (Right of "
            "access within 7 days free of charge), Regulation 10 (Right to rectification within 14 days), "
            "Regulation 11 (Restriction of processing within 14 days), and Regulation 12 (Right to erasure within 14 days)."
        ),
        "metadata": {"topic": "rights_timelines", "source": "Legal Notice No. 263", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection (General) Regulations, 2021",
        "section_ref": "Regulation 19",
        "citation": "Data Protection (General) Regulations, 2021, Regulation 19",
        "content": (
            "Requires Data Controllers to establish and publish concrete data retention schedules and periodically "
            "audit stored personal data to ensure irreversible erasure, anonymization, or pseudonymization upon expiry."
        ),
        "metadata": {"topic": "retention_schedule", "source": "Legal Notice No. 263", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection (General) Regulations, 2021",
        "section_ref": "Part VII (Regulations 40-48)",
        "citation": "Data Protection (General) Regulations, 2021, Part VII (Regulations 40-48)",
        "content": (
            "Prescribes mandatory legal instruments for transferring personal data outside Kenya (including foreign "
            "cloud hosting on AWS, Azure, Google Cloud, or overseas SaaS): binding corporate rules, ODPC-approved "
            "standard data protection contractual clauses, adequacy decisions, explicit consent, and transfer impact assessments."
        ),
        "metadata": {"topic": "cross_border_regulations", "source": "Legal Notice No. 263", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Data Protection (Complaints Handling Procedure and Enforcement) Regulations, 2021",
        "section_ref": "Regulation 4",
        "citation": "Data Protection (Complaints Handling Procedure and Enforcement) Regulations, 2021, Regulation 4",
        "content": (
            "Operationalizes Section 56 of the DPA by prescribing the formal procedure for data subjects to lodge "
            "complaints with the ODPC."
        ),
        "metadata": {"topic": "complaints_procedure", "source": "Legal Notice No. 264", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Tax Procedures Act, 2015 & Income Tax Act (Cap. 470)",
        "section_ref": "Section 23(1) & Section 54A",
        "citation": "Tax Procedures Act, 2015, Section 23(1) & Income Tax Act Cap. 470, Section 54A",
        "content": (
            "Mandates Kenyan businesses to retain commercial invoices, receipts, payment logs, and financial "
            "transaction records for a minimum statutory period of seven (7) years for Kenya Revenue Authority (KRA) "
            "tax audit purposes—providing the legal basis for 7-year financial retention schedules under DPA Section 25(g) and Section 39."
        ),
        "metadata": {"topic": "kra_financial_retention", "source": "Tax Procedures Act 2015 / Income Tax Act Cap 470", "migration": "legal_opinion_2026"},
    },
    {
        "act_title": "Computer Misuse and Cybercrimes Act, 2018",
        "section_ref": "Sections 16 & 40",
        "citation": "Computer Misuse and Cybercrimes Act, 2018, Sections 16 & 40",
        "content": (
            "Penalizes unauthorized access to computer systems and mandates timely cyber incident reporting, "
            "reinforcing the 72-hour personal data breach notification duty to the ODPC under Section 43 of the "
            "Data Protection Act, 2019."
        ),
        "metadata": {"topic": "cybercrime_breach_reporting", "source": "Computer Misuse and Cybercrimes Act 2018", "migration": "legal_opinion_2026"},
    },
]


def run_migration() -> None:
    logger.info("Loading embedding model: BAAI/bge-small-en-v1.5...")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    inserted = 0
    updated = 0
    skipped = 0

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            for item in STATUTORY_CHUNKS:
                citation = item["citation"]
                text_to_embed = f"{citation} - {item['content']}"
                vec = model.encode(text_to_embed, normalize_embeddings=True).tolist()
                assert len(vec) == 384, f"Expected 384-dim vector, got {len(vec)}"

                cur.execute(
                    "SELECT id, content FROM legal_chunks WHERE citation = %s LIMIT 1;",
                    (citation,),
                )
                existing = cur.fetchone()

                if existing:
                    if (existing["content"] or "").strip() == item["content"].strip():
                        skipped += 1
                        logger.info("SKIPPED (already up to date): %s (ID %s)", citation, existing["id"])
                    else:
                        cur.execute(
                            """
                            UPDATE legal_chunks
                            SET act_title = %s,
                                section_ref = %s,
                                content = %s,
                                embedding = %s::vector,
                                metadata = %s::jsonb
                            WHERE id = %s;
                            """,
                            (
                                item["act_title"],
                                item["section_ref"],
                                item["content"],
                                vec,
                                json.dumps(item["metadata"]),
                                existing["id"],
                            ),
                        )
                        updated += 1
                        logger.info("UPDATED existing row (no duplicate): %s (ID %s)", citation, existing["id"])
                else:
                    cur.execute(
                        """
                        INSERT INTO legal_chunks (act_title, section_ref, citation, content, embedding, metadata)
                        VALUES (%s, %s, %s, %s, %s::vector, %s::jsonb)
                        RETURNING id;
                        """,
                        (
                            item["act_title"],
                            item["section_ref"],
                            citation,
                            item["content"],
                            vec,
                            json.dumps(item["metadata"]),
                        ),
                    )
                    new_id = cur.fetchone()["id"]
                    inserted += 1
                    logger.info("INSERTED new row: %s (ID %s)", citation, new_id)

            conn.commit()

            cur.execute("SELECT COUNT(*) AS total, COUNT(embedding) AS with_embeddings FROM legal_chunks;")
            summary = cur.fetchone()

    print("\n=== MIGRATION SUMMARY ===")
    print(f"Inserted new rows: {inserted}")
    print(f"Updated existing rows: {updated}")
    print(f"Skipped unchanged rows: {skipped}")
    print(f"Total rows in legal_chunks: {summary['total']} (with 384d embeddings: {summary['with_embeddings']})")


if __name__ == "__main__":
    run_migration()
