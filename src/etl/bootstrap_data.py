from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from typing import Any

from src.config import (
    BOOTSTRAP_JUDGMENT_COUNT,
    BOOTSTRAP_MAX_DATE,
    CATEGORIES,
    CATEGORY_DEFAULT_COURT,
    CITIES,
    CITY_TO_HIGH_COURT,
    NOT_FOUND,
)

STATUTE_SEED: list[tuple[str, str, str, str, str, str]] = [
    ("PPC", "Pakistan Penal Code 1860", "302", "Punishment of qatl-i-amd", "Criminal", "Intentional murder (qatl-i-amd); punishable by qisas, death or imprisonment for life as ta'zir depending on the clause applied."),
    ("PPC", "Pakistan Penal Code 1860", "324", "Attempt to commit qatl-i-amd", "Criminal", "Attempt to commit intentional murder with intent or knowledge likely to cause death."),
    ("PPC", "Pakistan Penal Code 1860", "379", "Punishment for theft", "Criminal", "Dishonest taking of movable property out of possession without consent; imprisonment, fine or both."),
    ("PPC", "Pakistan Penal Code 1860", "406", "Punishment for criminal breach of trust", "Criminal", "Dishonest misappropriation of property entrusted to a person; imprisonment, fine or both."),
    ("PPC", "Pakistan Penal Code 1860", "420", "Cheating and dishonestly inducing delivery of property", "Criminal", "Deceiving a person and dishonestly inducing delivery of property or alteration of a valuable security."),
    ("PPC", "Pakistan Penal Code 1860", "489-F", "Dishonestly issuing a cheque", "Criminal", "Dishonestly issuing a cheque towards repayment of a loan or fulfilment of an obligation that is dishonoured on presentation; imprisonment, fine or both."),
    ("CrPC", "Code of Criminal Procedure 1898", "154", "Information in cognizable cases", "Criminal", "Recording of the First Information Report on information of a cognizable offence."),
    ("CrPC", "Code of Criminal Procedure 1898", "173", "Report of police officer on completion of investigation", "Criminal", "Police report (challan) submitted to the magistrate after investigation."),
    ("CrPC", "Code of Criminal Procedure 1898", "497", "When bail may be taken in non-bailable offence", "Criminal", "Court discretion to grant or refuse bail in non-bailable offences, including the further-inquiry ground."),
    ("CrPC", "Code of Criminal Procedure 1898", "498", "Power to direct admission to bail", "Criminal", "High Court or Court of Session may direct admission to bail, including pre-arrest bail."),
    ("CrPC", "Code of Criminal Procedure 1898", "561-A", "Saving of inherent powers of High Court", "Criminal", "Inherent power of the High Court to prevent abuse of process and secure the ends of justice."),
    ("TPA", "Transfer of Property Act 1882", "54", "Sale defined", "Property", "Transfer of ownership in exchange for a price; immovable property of value of one hundred rupees or more requires a registered instrument."),
    ("TPA", "Transfer of Property Act 1882", "53-A", "Part performance", "Property", "Protection of a transferee who has taken possession under a written contract and performed or is willing to perform it."),
    ("TPA", "Transfer of Property Act 1882", "41", "Transfer by ostensible owner", "Property", "Protection of a transferee in good faith for consideration from a person who is the ostensible owner with the owner's consent."),
    ("Registration Act", "Registration Act 1908", "17", "Documents of which registration is compulsory", "Property", "Compulsory registration of specified instruments affecting immovable property."),
    ("SRA", "Specific Relief Act 1877", "8", "Recovery of specific immovable property", "Property", "Person entitled to the possession of specific immovable property may recover it in the manner provided by the Code of Civil Procedure."),
    ("SRA", "Specific Relief Act 1877", "9", "Suit by person dispossessed of immovable property", "Property", "Summary suit for recovery of possession by a person dispossessed otherwise than in due course of law, within six months."),
    ("SRA", "Specific Relief Act 1877", "12", "Specific performance of contracts", "Property", "Circumstances in which specific performance of a contract is enforceable by the court."),
    ("SRA", "Specific Relief Act 1877", "42", "Discretion of court as to declaration of status or right", "Civil", "Suit for a declaration of legal character or right to property."),
    ("SRA", "Specific Relief Act 1877", "54", "Perpetual injunctions when granted", "Civil", "Perpetual injunction to prevent breach of an obligation existing in favour of the applicant."),
    ("Limitation Act", "Limitation Act 1908", "113 (Art.)", "Suit for specific performance of a contract", "Property", "Three years from the date fixed for performance, or when the plaintiff has notice of refusal."),
    ("Contract Act", "Contract Act 1872", "10", "What agreements are contracts", "Business/Contract", "Agreements made by free consent of competent parties for a lawful consideration and object are contracts."),
    ("Contract Act", "Contract Act 1872", "23", "What considerations and objects are lawful", "Business/Contract", "Consideration or object is unlawful if forbidden by law, defeats law, is fraudulent, or is immoral or against public policy."),
    ("Contract Act", "Contract Act 1872", "73", "Compensation for loss or damage caused by breach", "Business/Contract", "Party suffering a breach is entitled to compensation for loss naturally arising from the breach."),
    ("Contract Act", "Contract Act 1872", "74", "Compensation for breach where penalty stipulated", "Business/Contract", "Reasonable compensation not exceeding the amount named when a sum is stipulated as payable on breach."),
    ("CPC", "Code of Civil Procedure 1908", "9", "Courts to try all civil suits", "Civil", "Civil courts have jurisdiction over all suits of a civil nature unless barred."),
    ("CPC", "Code of Civil Procedure 1908", "12(2)", "Challenge to judgment obtained by fraud or misrepresentation", "Civil", "Application to set aside a judgment or decree obtained by fraud, misrepresentation or want of jurisdiction."),
    ("CPC", "Code of Civil Procedure 1908", "O.VII R.11", "Rejection of plaint", "Civil", "Plaint is rejected for no cause of action, undervaluation, insufficient stamp or when barred by law."),
    ("CPC", "Code of Civil Procedure 1908", "O.XXXIX R.1-2", "Temporary injunctions", "Civil", "Interim injunction to restrain waste, alienation or injury to property pending suit."),
    ("CPC", "Code of Civil Procedure 1908", "O.XXXVII", "Summary procedure on negotiable instruments", "Business/Contract", "Summary suits on bills, hundis and promissory notes with leave to defend."),
    ("QSO", "Qanun-e-Shahadat Order 1984", "17", "Competence and number of witnesses", "Civil", "Competence of witnesses and the required number for financial and future obligations."),
    ("QSO", "Qanun-e-Shahadat Order 1984", "79", "Proof of execution of document required by law to be attested", "Civil", "Attested documents must be proved by calling at least two attesting witnesses."),
    ("ITO", "Income Tax Ordinance 2001", "122", "Amendment of assessments", "Tax", "Commissioner's power to amend assessments within the prescribed period."),
    ("ITO", "Income Tax Ordinance 2001", "127", "Appeal to the Commissioner (Appeals)", "Tax", "First appeal against an assessment order."),
    ("ITO", "Income Tax Ordinance 2001", "131", "Appeal to the Appellate Tribunal", "Tax", "Second appeal before the Appellate Tribunal Inland Revenue."),
    ("ITO", "Income Tax Ordinance 2001", "133", "Reference to the High Court", "Tax", "Reference on a question of law arising from the Tribunal's order."),
    ("ITO", "Income Tax Ordinance 2001", "177", "Audit", "Tax", "Commissioner's power to call for records and conduct an audit."),
    ("STA", "Sales Tax Act 1990", "11", "Assessment of tax and recovery of tax not levied or short levied", "Tax", "Assessment and recovery where tax has not been paid or has been short paid or wrongly refunded."),
    ("STA", "Sales Tax Act 1990", "33", "Offences and penalties", "Tax", "Penalties for specified offences under the Act."),
    ("STA", "Sales Tax Act 1990", "46", "Appeal to the Appellate Tribunal", "Tax", "Appeal to the Appellate Tribunal against orders of the Commissioner (Appeals)."),
    ("FCA", "Family Courts Act 1964", "5", "Jurisdiction", "Family", "Family Courts have exclusive jurisdiction over matters in the Schedule: dissolution of marriage, dower, maintenance, custody."),
    ("FCA", "Family Courts Act 1964", "10", "Pre-trial proceedings", "Family", "Written statement and mandatory pre-trial reconciliation effort."),
    ("FCA", "Family Courts Act 1964", "17A", "Interim maintenance", "Family", "Power to award interim maintenance during proceedings."),
    ("MFLO", "Muslim Family Laws Ordinance 1961", "7", "Talaq", "Family", "Procedure for pronouncement and notice of talaq to the Chairman and wife."),
    ("MFLO", "Muslim Family Laws Ordinance 1961", "9", "Maintenance", "Family", "Wife's complaint for failure to maintain and the Arbitration Council's role."),
    ("DMMA", "Dissolution of Muslim Marriages Act 1939", "2", "Grounds for decree for dissolution of marriage", "Family", "Grounds on which a Muslim wife may obtain a decree for dissolution of marriage."),
    ("GWA", "Guardians and Wards Act 1890", "25", "Title of guardian to custody of ward", "Family", "Court's power to order return of a ward to the guardian's custody guided by the welfare of the minor."),
]

_HIGH_COURTS = {
    "Supreme Court of Pakistan": 36,
    "Lahore High Court": 28,
    "Sindh High Court": 28,
    "Islamabad High Court": 28,
    "Peshawar High Court": 28,
    "Balochistan High Court": 28,
}
_CAT_BIAS = {
    "Property": -0.1,
    "Business/Contract": 0.2,
    "Tax": -0.3,
    "Criminal": 0.1,
    "Family": 0.0,
    "Civil": 0.0,
}


def generate_statute_records() -> list[dict[str, Any]]:
    """Build legal_records dicts from the curated Pakistani STATUTE_SEED table."""
    records: list[dict[str, Any]] = []
    for act_short, act_full, section, heading, category, summary in STATUTE_SEED:
        rec_id = f"STAT-{act_short.replace(' ', '')}-{section}"
        records.append(
            {
                "record_id": rec_id,
                "record_type": "statute",
                "title_or_citation": f"{act_short} s.{section} — {heading}",
                "country": "Pakistan",
                "city": None,
                "court_or_forum": None,
                "case_category": category,
                "applicable_laws_json": json.dumps([f"{act_short} s.{section}"]),
                "date_filed": None,
                "date_decided": None,
                "judge_or_bench": None,
                "case_summary": f"{summary} (Paraphrase for retrieval; verify against the official text.)",
                "judge_decision": None,
                "outcome_label": None,
                "full_text": f"{act_full}, section {section}: {heading}. {summary}",
            }
        )
    return records


def generate_synthetic_judgments(
    n: int = BOOTSTRAP_JUDGMENT_COUNT, seed: int = 42
) -> list[dict[str, Any]]:
    """Deterministically generate synthetic bootstrap judgments labelled SYN-NNN."""
    rng = random.Random(seed)
    start_date = date(2016, 1, 1)
    end_date = date(2022, 12, 31)
    max_date = date.fromisoformat(BOOTSTRAP_MAX_DATE)
    span_days = (end_date - start_date).days

    all_laws = [f"{r[0]} s.{r[2]}" for r in STATUTE_SEED]
    by_cat_laws: dict[str, list[str]] = {c: [] for c in CATEGORIES}
    for act_short, _, section, _, cat, _ in STATUTE_SEED:
        by_cat_laws.setdefault(cat, []).append(f"{act_short} s.{section}")

    records: list[dict[str, Any]] = []
    for i in range(1, n + 1):
        category = CATEGORIES[(i - 1) % 6]
        city = rng.choice(CITIES)
        court = CATEGORY_DEFAULT_COURT[category]
        if rng.random() < 0.25:
            court = CITY_TO_HIGH_COURT[city]
        if rng.random() < 0.05:
            court = "Supreme Court of Pakistan"

        amount = rng.choice([150000, 400000, 1200000, 2500000, 8000000, 25000000])
        include_amount = True
        if category in ("Criminal", "Family") and rng.random() < 0.5:
            include_amount = False

        docs = rng.random() < 0.55
        witness = rng.random() < 0.5
        barred = rng.random() < 0.15
        defect = rng.random() < 0.20

        n_laws = rng.randint(1, 4)
        pool = by_cat_laws.get(category) or all_laws
        if len(pool) >= n_laws:
            laws = rng.sample(pool, n_laws)
        else:
            laws = rng.sample(all_laws, n_laws)

        z = (
            -0.4
            + 1.3 * float(docs)
            + 0.6 * float(witness)
            - 1.8 * float(barred)
            - 1.6 * float(defect)
            + 0.1 * len(laws)
            + _CAT_BIAS[category]
        )
        p = 1.0 / (1.0 + math.exp(-z))
        outcome_label = int(rng.random() < p)

        filed_dt = start_date + timedelta(days=rng.randint(0, span_days))
        base = _HIGH_COURTS.get(court, 14)
        months = max(2, round(base * rng.lognormvariate(0, 0.4)))
        decided_dt = min(filed_dt + timedelta(days=months * 30), max_date)

        parts = [f"A {category} dispute was brought before the {court} at {city}."]
        if include_amount:
            parts.append(f"The sum in dispute is PKR {amount:,}.")
        if docs:
            parts.append(
                "The primary party produced a registered deed, a signed agreement and a cheque with bank statement."
            )
        else:
            parts.append("The primary party relied solely on oral assertions.")
        if witness:
            parts.append("Two eyewitnesses and an affidavit supported the account.")
        if barred:
            parts.append("The opposing side argued the proceedings were time-barred by limitation.")
        if defect:
            parts.append("The forum noted the filing was non-maintainable for improper verification.")

        case_summary = " ".join(parts)
        judge_decision = (
            "Relief granted to the primary party."
            if outcome_label == 1
            else "Relief refused; matter dismissed."
        )
        rec_id = f"SYN-{i:03d}"

        records.append(
            {
                "record_id": rec_id,
                "record_type": "judgment",
                "title_or_citation": f"{rec_id} (synthetic training sample)",
                "country": "Pakistan",
                "city": city,
                "court_or_forum": court,
                "case_category": category,
                "applicable_laws_json": json.dumps(laws),
                "date_filed": filed_dt.isoformat(),
                "date_decided": decided_dt.isoformat(),
                "judge_or_bench": NOT_FOUND,
                "case_summary": case_summary,
                "judge_decision": judge_decision,
                "outcome_label": outcome_label,
                "full_text": f"{case_summary} {judge_decision}",
            }
        )
    return records
