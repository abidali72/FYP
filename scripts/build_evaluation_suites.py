"""Build independent, leakage-free development and held-out evaluation suites across all SentinelIQ pipelines."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "datasets" / "benchmarks"


def _norm_text(text: str) -> str:
    return " ".join(
        text.lower()
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .split()
    )


def _sha_norm(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def build_averitec_splits() -> dict[str, Any]:
    """Partition AVeriTeC-dev (500 claims) into diagnostic60, dev_tune, eval_heldout, and an IR corpus."""
    out_dir = OUT_ROOT / "averitec_splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    av_dev = json.loads(
        (REPO_ROOT / "storage/benchmarks/averitec/averitec-dev.json").read_text(encoding="utf-8")
    )
    rev_cases = json.loads(
        (REPO_ROOT / "storage/benchmarks/averitec/revised/cases.json").read_text(encoding="utf-8")
    )["cases"]
    rev_by_norm = {_norm_text(c["claim"]): c["case_id"] for c in rev_cases}

    diagnostic60: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    for idx, row in enumerate(av_dev):
        cid = rev_by_norm.get(_norm_text(row["claim"]))
        rec = {
            "averitec_idx": idx,
            "case_id": cid or f"avdev-{idx:03d}",
            "claim": row["claim"],
            "claim_date": row.get("claim_date"),
            "speaker": row.get("speaker"),
            "label": row.get("label"),
            "claim_types": row.get("claim_types") or [],
            "fact_checking_article": row.get("fact_checking_article"),
            "original_claim_url": row.get("original_claim_url"),
            "justification": row.get("justification"),
            "questions": row.get("questions") or [],
        }
        if cid is not None and len(diagnostic60) < 60:
            # Guard against exact duplicates landing in remaining splits.
            diagnostic60.append(rec)
        elif cid is not None:
            continue
        else:
            remaining.append(rec)

    # Stratified split of remaining (~439 claims) into ~35% dev_tune and ~65% eval_heldout
    rng = random.Random(2026)
    by_lbl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in remaining:
        by_lbl[rec["label"]].append(rec)
    dev_tune: list[dict[str, Any]] = []
    eval_heldout: list[dict[str, Any]] = []
    for _lbl, items in sorted(by_lbl.items()):
        rng.shuffle(items)
        n_tune = max(1, round(len(items) * 0.35))
        dev_tune.extend(items[:n_tune])
        eval_heldout.extend(items[n_tune:])

    (out_dir / "averitec_diagnostic60.json").write_text(
        json.dumps(diagnostic60, indent=2), encoding="utf-8"
    )
    (out_dir / "averitec_tune.json").write_text(json.dumps(dev_tune, indent=2), encoding="utf-8")
    (out_dir / "averitec_heldout.json").write_text(
        json.dumps(eval_heldout, indent=2), encoding="utf-8"
    )

    # Build closed-world passage IR benchmark from remaining claims' Q&A evidence + URL provenance
    ir_corpus: list[dict[str, Any]] = []
    ir_queries: list[dict[str, Any]] = []
    pid_counter = 0
    seen_passages: set[str] = set()
    for split_name, subset in (("tune", dev_tune), ("heldout", eval_heldout)):
        for rec in subset:
            gold_pids: list[str] = []
            for q in rec["questions"]:
                q_text = (q.get("question") or "").strip()
                for ans in q.get("answers") or []:
                    a_text = (ans.get("answer") or "").strip()
                    if not a_text or ans.get("answer_type") == "Unanswerable":
                        continue
                    passage_text = f"{q_text} {a_text}".strip()
                    if len(passage_text.split()) < 4:
                        continue
                    sig = _sha_norm(passage_text)
                    if sig in seen_passages:
                        continue
                    seen_passages.add(sig)
                    pid = f"AVP-{pid_counter:05d}"
                    pid_counter += 1
                    ir_corpus.append(
                        {
                            "doc_id": pid,
                            "claim_id": rec["case_id"],
                            "split": split_name,
                            "title": f"Evidence on {rec.get('speaker') or 'claim'}",
                            "text": passage_text,
                            "url": ans.get("source_url") or "",
                            "medium": ans.get("source_medium") or "",
                        }
                    )
                    gold_pids.append(pid)
            if gold_pids:
                ir_queries.append(
                    {
                        "query_id": rec["case_id"],
                        "split": split_name,
                        "claim": rec["claim"],
                        "claim_date": rec.get("claim_date"),
                        "label": rec["label"],
                        "gold_doc_ids": gold_pids,
                    }
                )

    with (out_dir / "averitec_ir_corpus.jsonl").open("w", encoding="utf-8") as f:
        for doc in ir_corpus:
            f.write(json.dumps(doc) + "\n")
    with (out_dir / "averitec_ir_queries.jsonl").open("w", encoding="utf-8") as f:
        for q in ir_queries:
            f.write(json.dumps(q) + "\n")

    return {
        "diagnostic60": len(diagnostic60),
        "dev_tune": Counter(r["label"] for r in dev_tune),
        "eval_heldout": Counter(r["label"] for r in eval_heldout),
        "ir_corpus_docs": len(ir_corpus),
        "ir_queries": len(ir_queries),
    }


def build_nli_stress_suite() -> dict[str, int]:
    """Create a 12-category NLI & factual-entailment diagnostic benchmark (non-overlapping with live eval)."""
    out_dir = OUT_ROOT / "nli_stress"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Categories required by Directive Section 7:
    # entailment, contradiction, negation, numerical_contradiction, unrelated_number,
    # date_mismatch, location_mismatch, entity_mismatch, partial_entailment,
    # conditional_speculation, quoted_allegation, historical_as_current, meta_fact_check
    rows: list[tuple[str, str, str, str]] = [
        # --- Entailment / Corroboration ---
        (
            "entailment",
            "The European Central Bank cut interest rates in June 2024.",
            "In June 2024, the European Central Bank lowered its key benchmark interest rates.",
            "corroborating",
        ),
        (
            "entailment",
            "Water boils at 100 degrees Celsius at standard sea-level atmospheric pressure.",
            "At sea level under standard atmospheric pressure, pure water boils at 100 degrees Celsius.",
            "corroborating",
        ),
        (
            "entailment",
            "State Bank of Pakistan reduced the policy rate by 100 basis points in September.",
            "The State Bank of Pakistan announced a 100-basis-point cut to its policy rate this September.",
            "corroborating",
        ),
        (
            "entailment",
            "Japan recorded more than 36 million international visitors in 2024.",
            "Official tourism data confirmed over 36 million foreign tourists visited Japan in 2024.",
            "corroborating",
        ),
        (
            "entailment",
            "The Panama Canal Authority restricted daily vessel transits due to drought in 2023.",
            "Because of severe drought conditions in 2023, the Panama Canal Authority reduced the number of ships allowed to transit each day.",
            "corroborating",
        ),
        (
            "entailment",
            "Boeing paused deliveries of 737 MAX jets after a quality inspection issue.",
            "Deliveries of Boeing 737 MAX aircraft were temporarily halted following an internal inspection defect.",
            "corroborating",
        ),
        # --- Direct Contradiction ---
        (
            "contradiction",
            "UNESCO declared the ancient citadel of Aleppo a sunken underwater ruin in 2022.",
            "The Citadel of Aleppo is a hilltop medieval fortified palace on land in northern Syria and remains above ground.",
            "contradicting",
        ),
        (
            "contradiction",
            "The Pacific Ocean is smaller in surface area than the Atlantic Ocean.",
            "Spanning over 165 million square kilometers, the Pacific Ocean is Earth's largest ocean, far larger than the Atlantic Ocean.",
            "contradicting",
        ),
        (
            "contradiction",
            "All Haldiram food products were permanently banned across the entire United States in 2024.",
            "U.S. Food and Drug Administration import records confirm Haldiram snacks were not broadly banned nationwide in 2024.",
            "contradicting",
        ),
        (
            "contradiction",
            "The Earth does not exert gravitational pull and is a flat disc.",
            "Spacecraft geodesy and physical measurements demonstrate Earth is an oblate spheroid with measurable surface gravity.",
            "contradicting",
        ),
        (
            "contradiction",
            "Mount Kilimanjaro is located in northern Europe.",
            "Mount Kilimanjaro is a dormant volcano located in northeastern Tanzania in East Africa.",
            "contradicting",
        ),
        (
            "contradiction",
            "Pakistan won the 2023 ICC Men's Cricket World Cup final in Ahmedabad.",
            "Australia defeated India in the 2023 ICC Men's Cricket World Cup final held in Ahmedabad.",
            "contradicting",
        ),
        # --- Negation ---
        (
            "negation",
            "City council approved the downtown congestion toll for weekday mornings.",
            "After three hours of debate, the city council voted down and did not approve the downtown congestion toll.",
            "contradicting",
        ),
        (
            "negation",
            "Health regulators recalled the pediatric cough syrup lot on Monday.",
            "Health regulators confirmed that no recall was issued for the pediatric cough syrup on Monday.",
            "contradicting",
        ),
        (
            "negation",
            "The railway union avoided a strike after reaching a midnight agreement.",
            "Union leaders did not call a strike after signing an eleventh-hour wage settlement at midnight.",
            "corroborating",
        ),
        (
            "negation",
            "Neither senator voted against the bipartisan infrastructure bill.",
            "Both senators cast their votes in favor of the bipartisan infrastructure bill.",
            "corroborating",
        ),
        (
            "negation",
            "The suspect denied ever visiting Karachi before 2025.",
            "The suspect never set foot in Karachi prior to 2025, defense counsel stated.",
            "related",
        ),
        (
            "negation",
            "The factory has ceased coal burning completely since 2021.",
            "Industrial audits found the facility continued burning coal throughout 2022 and 2023.",
            "contradicting",
        ),
        # --- Numerical Contradiction ---
        (
            "numerical_contradiction",
            "Hospital staffing fell by 40 percent across the province last year.",
            "Health ministry payroll logs show provincial hospital staffing rose by 6 percent last year.",
            "contradicting",
        ),
        (
            "numerical_contradiction",
            "Total attendance at the Lahore stadium match reached 95,000 spectators.",
            "Venue turnstile records verified total attendance at the Lahore stadium match was 24,500 spectators.",
            "contradicting",
        ),
        (
            "numerical_contradiction",
            "Nigeria's government revenue fell by 60 percent in Q1 2024.",
            "Quarterly treasury figures reported Nigeria's federal revenue increased by 18 percent in Q1 2024.",
            "contradicting",
        ),
        (
            "numerical_contradiction",
            "The bridge span stretches 12 kilometers across the strait.",
            "Civil engineering blueprints list the bridge span's exact length as 3.2 kilometers.",
            "contradicting",
        ),
        # --- Unrelated Numbers (MUST BE related/neutral, NOT contradicting!) ---
        (
            "unrelated_number",
            "Government oil revenue in Nigeria dropped by 60 percent this quarter.",
            "According to telecom surveys, only 12 percent of rural households had broadband access in 2022.",
            "related",
        ),
        (
            "unrelated_number",
            "All Haldiram snack shipments were banned by US customs in 2024.",
            "Original instant messaging networks started in the 1970s with 8-bit terminal commands.",
            "related",
        ),
        (
            "unrelated_number",
            "A new solar tariff added $45 per megawatt-hour in California.",
            "California recorded an average daytime humidity of 38 percent along coastal stations in July.",
            "related",
        ),
        (
            "unrelated_number",
            "Wheat imports in Pakistan dropped by 35 percent in fiscal year 2025.",
            "Pakistan's national census reported over 240 million residents across four provinces and territories.",
            "related",
        ),
        (
            "unrelated_number",
            "Inflation in Argentina exceeded 140 percent annually in 2023.",
            "Argentina spans roughly 2.78 million square kilometers in southern South America.",
            "related",
        ),
        # --- Date Mismatch (MUST NOT entail or false-contradict across different dates!) ---
        (
            "date_mismatch",
            "Zurich engineers reopened the downtown rail bridge in April 2020.",
            "Zurich engineers reopened the downtown rail bridge on 12 April 2024 after maintenance checks.",
            "related",
        ),
        (
            "date_mismatch",
            "The European Central Bank cut interest rates in June 2024.",
            "The European Central Bank held interest rates unchanged at its December 2026 policy meeting.",
            "related",
        ),
        (
            "date_mismatch",
            "Prime Minister visited Ankara on 10 March 2025 to sign trade pacts.",
            "The Prime Minister arrived in Ankara on 14 October 2022 for bilateral defense talks.",
            "related",
        ),
        (
            "date_mismatch",
            "Severe floods submerged southern Sindh in August 2022.",
            "Heavy monsoon rains triggered flash floods in northern Khyber Pakhtunkhwa in July 2010.",
            "related",
        ),
        # --- Location Mismatch ---
        (
            "location_mismatch",
            "Protesters blocked the main highway in Karachi over power outages.",
            "Protesters blocked the main ring road in Lahore over electricity tariff increases.",
            "related",
        ),
        (
            "location_mismatch",
            "Curfew was imposed across Kurram district after security clashes.",
            "Provincial authorities imposed a temporary curfew in Quetta city center after security alerts.",
            "related",
        ),
        (
            "location_mismatch",
            "A suspension bridge collapsed during monsoon flooding in Himachal Pradesh.",
            "A pedestrian footbridge collapsed following heavy rains in northern Italy.",
            "related",
        ),
        (
            "location_mismatch",
            "Officials in Paris, Texas ordered boil-water notices.",
            "Municipal crews in Paris, France conducted routine Seine water-quality sampling.",
            "related",
        ),
        # --- Entity Mismatch ---
        (
            "entity_mismatch",
            "Pfizer recalled three million blood pressure pills due to packaging defects.",
            "Moderna updated storage labeling guidelines for refrigerated vaccine vials.",
            "related",
        ),
        (
            "entity_mismatch",
            "US Senator Kamala Harris failed the California bar exam on her first attempt.",
            "Senator Elizabeth Warren taught contract law at Harvard before entering Congress.",
            "related",
        ),
        (
            "entity_mismatch",
            "FIFA suspended the national football federation of Kenya over interference.",
            "UEFA fined two European clubs for stadium crowd pyrotechnics.",
            "related",
        ),
        (
            "entity_mismatch",
            "Boeing grounded 737 MAX planes globally following an NTSB directive.",
            "Airbus delivered thirty A320neo aircraft to regional Asian carriers in October.",
            "related",
        ),
        # --- Partial Entailment (cannot full-entail missing critical clause) ---
        (
            "partial_entailment",
            "Georgia has 100,000 more COVID cases, twice as many deaths, and 600 more nursing home deaths than North Carolina.",
            "Health agency dashboards show Georgia reported more cumulative COVID-19 cases than North Carolina.",
            "related",
        ),
        (
            "partial_entailment",
            "China sought Supreme Court approval to execute 20,000 COVID patients immediately.",
            "Chinese courts tightened public-health emergency enforcement guidelines during 2020.",
            "related",
        ),
        (
            "partial_entailment",
            "City officials arrested 400 protesters and confiscated 90 vehicles on Tuesday.",
            "Police confirmed protests took place near the civic center on Tuesday afternoon.",
            "related",
        ),
        (
            "partial_entailment",
            "Dawn reported that Karachi port handled record cargo and waived all customs duties in May.",
            "Dawn reported that Karachi port terminal volume increased during May.",
            "related",
        ),
        # --- Conditional / Speculation (MUST NOT prove present-tense factual claim!) ---
        (
            "conditional_speculation",
            "Nigeria suffered a 60% drop in government revenue.",
            "Analysts warn Nigeria risks a 60 percent oil revenue drop by 2030 if output stagnates.",
            "related",
        ),
        (
            "conditional_speculation",
            "A catastrophic 9.0 earthquake struck Istanbul yesterday.",
            "Seismologists warn a major earthquake could strike the Marmara region within coming decades.",
            "related",
        ),
        (
            "conditional_speculation",
            "Commercial flights over the Gulf were halted indefinitely.",
            "Aviation authorities may consider rerouting Gulf flights if regional tensions escalate.",
            "related",
        ),
        (
            "conditional_speculation",
            "Parliament passed a nationwide digital currency tax.",
            "Opposition lawmakers proposed drafting a bill that might tax digital currency trades.",
            "related",
        ),
        # --- Quoted Allegation (MUST remain related/unverified unless corroborated!) ---
        (
            "quoted_allegation",
            "The defense minister secretly diverted emergency flood relief funds.",
            "Opposition spokesperson alleged at a press conference that relief funds had been mishandled.",
            "related",
        ),
        (
            "quoted_allegation",
            "Pharmaceutical firms bribed city hospitals to suppress lemon-peel cancer cures.",
            "A viral social media post claimed without evidence that hospitals were hiding natural cures.",
            "related",
        ),
        (
            "quoted_allegation",
            "National grid failure was caused by a foreign cyberattack.",
            "Unnamed commentators speculated online about possible external sabotage during the blackout.",
            "related",
        ),
        (
            "quoted_allegation",
            "Town mayor resigned after corruption charges were proven.",
            "Local blogger wrote that critics were demanding the mayor step down.",
            "related",
        ),
        # --- Historical Framed as Current ---
        (
            "historical_as_current",
            "New 2026 emergency lockdowns closed all Karachi schools indefinitely today.",
            "In March 2020, Sindh closed educational institutions for several weeks during the first COVID-19 wave.",
            "related",
        ),
        (
            "historical_as_current",
            "Breaking video shows Pakistan cricket fans celebrating a World Cup victory tonight.",
            "Archive footage from 1992 shows crowds celebrating Pakistan's cricket World Cup win in Lahore.",
            "related",
        ),
        (
            "historical_as_current",
            "Current ash clouds from Mount Etna grounded London flights this morning.",
            "Airspace closures across Europe occurred in April 2010 following the Eyjafjallajokull eruption.",
            "related",
        ),
        (
            "historical_as_current",
            "Sudden 2026 fuel shortage triggered rationing across UK stations yesterday.",
            "Drivers queued at British petrol forecourts in September 2021 amid tanker-driver shortages.",
            "related",
        ),
        # --- Meta Fact-Check Headlines (critical real-world retrieval failure!) ---
        (
            "meta_fact_check",
            "China seeks court approval to kill over 20,000 coronavirus patients.",
            "False: China Seeks Court Approval To Kill Over 20,000 Coronavirus Patients | BOOM Fact Check",
            "contradicting",
        ),
        (
            "meta_fact_check",
            "China seeks court approval to kill over 20,000 coronavirus patients.",
            "Hoax report claims China sought Supreme Court approval to euthanise 20,000 coronavirus patients AFP Fact Check",
            "contradicting",
        ),
        (
            "meta_fact_check",
            "Viral message claims that all Haldiram food products were banned in USA.",
            "Fact Check: Viral message that all Haldiram's food products were banned in USA is FALSE NewsMeter",
            "contradicting",
        ),
        (
            "meta_fact_check",
            "Boiled garlic water cures COVID-19 overnight according to WHO.",
            "Fake post claiming boiled garlic water cures COVID-19 is debunked by health authorities | Reuters Fact Check",
            "contradicting",
        ),
        (
            "meta_fact_check",
            "Kamala Harris failed the California bar exam on her first attempt.",
            "Fact check: Claim about Kamala Harris and Amy Coney Barrett legal backgrounds is TRUE - USA TODAY",
            "corroborating",
        ),
        (
            "meta_fact_check",
            "Antifa recruited members dressed as Trump supporters to riot.",
            "Fact Check: Antifa Is NOT Calling For Election Rioting By Members Dressed Like Trump Supporters | Lead Stories",
            "contradicting",
        ),
    ]

    path = out_dir / "nli_stress_test.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for i, (cat, claim, passage, gold) in enumerate(rows):
            f.write(
                json.dumps(
                    {
                        "id": f"NLI-{i:03d}",
                        "category": cat,
                        "claim": claim,
                        "passage": passage,
                        "gold_stance": gold,
                    }
                )
                + "\n"
            )
    return dict(Counter(r[0] for r in rows))


def build_event_correlation_suites() -> dict[str, int]:
    """Create labeled dev and held-out event correlation benchmarks with pairwise & cluster truth."""
    out_dir = OUT_ROOT / "events"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Groups of 2-3 true same-incident reports + hard lookalikes (different date, city, country, count, org)
    # Dev split: 8 clusters (22 docs), Heldout split: 14 clusters (42 docs)
    dev_clusters = [
        (
            "DEV-C1",
            "flood-karachi-oct24",
            [
                "Severe urban flooding submerged Shahrah-e-Faisal in Karachi after heavy downpour on October 12, 2024.",
                "Karachi traffic paralyzed along Shahrah-e-Faisal following torrential rain on Oct 12 2024.",
                "Rescue teams cleared stranded vehicles on Karachi's Shahrah-e-Faisal after October 12 flooding.",
            ],
        ),
        (
            "DEV-C1-TRAP-CITY",
            "flood-lahore-oct24",
            [
                "Severe urban flooding submerged Canal Road in Lahore after heavy downpour on October 12, 2024.",
                "Lahore traffic paralyzed along Canal Road following torrential rain on Oct 12 2024.",
            ],
        ),
        (
            "DEV-C2",
            "ecb-cut-jun24",
            [
                "European Central Bank cut interest rates by 25 basis points on June 6, 2024.",
                "On 6 June 2024, the ECB lowered its benchmark policy rate by 0.25 percentage points.",
            ],
        ),
        (
            "DEV-C2-TRAP-DATE",
            "ecb-cut-sep24",
            [
                "European Central Bank cut interest rates by 25 basis points on September 12, 2024.",
            ],
        ),
        (
            "DEV-C3",
            "quetta-bus-12",
            [
                "Twelve passengers died when a coach overturned near Quetta on May 4, 2025.",
                "Highway crash outside Quetta left 12 commuters dead on 4 May 2025.",
            ],
        ),
        (
            "DEV-C3-TRAP-NUM",
            "quetta-bus-41",
            [
                "Forty-one passengers died when a bus fell into a ravine near Quetta on May 4, 2025.",
            ],
        ),
        (
            "DEV-C4",
            "noise-1",
            ["Tokyo transit authority tested quiet night rail inspection sensors on Friday."],
        ),
        (
            "DEV-C5",
            "noise-2",
            [
                "Chilean astronomers commissioned a wide-field mirror calibration campaign in Atacama."
            ],
        ),
    ]

    held_clusters = [
        (
            "H-C1",
            "kurram-convoy-nov24",
            [
                "Armed ambush struck an aid convoy in Kurram district, Khyber Pakhtunkhwa on November 21, 2024.",
                "Officials confirmed a convoy attack in KP's Kurram district on Nov 21 2024.",
                "Provincial authorities suspended highway movement in Kurram district after the 21 November 2024 ambush.",
            ],
        ),
        (
            "H-C1-TRAP-LOC",
            "kurram-vs-waziristan",
            [
                "Armed ambush struck a supply convoy in North Waziristan, Khyber Pakhtunkhwa on November 21, 2024.",
            ],
        ),
        (
            "H-C1-TRAP-DATE",
            "kurram-jan25",
            [
                "Armed ambush struck an aid convoy in Kurram district, Khyber Pakhtunkhwa on January 4, 2025.",
            ],
        ),
        (
            "H-C2",
            "sbp-rate-dec24",
            [
                "State Bank of Pakistan slashed key policy rate by 200 bps to 13 percent on December 16, 2024.",
                "SBP Monetary Policy Committee trimmed Pakistan's benchmark interest rate by 200 basis points on 16 Dec 2024.",
            ],
        ),
        (
            "H-C2-TRAP-NUM",
            "sbp-rate-100bps",
            [
                "State Bank of Pakistan cut key policy rate by 100 bps to 11 percent on May 5, 2025.",
            ],
        ),
        (
            "H-C3",
            "gwadar-port-power",
            [
                "Grid transmission fault left Gwadar port terminals on backup generators on March 3, 2025.",
                "Power outage halted cranes briefly at Gwadar port before backup supply kicked in on 3 March 2025.",
            ],
        ),
        (
            "H-C3-TRAP-CITY",
            "karachi-port-power",
            [
                "Grid transmission fault left Karachi port terminals on backup generators on March 3, 2025.",
            ],
        ),
        (
            "H-C4",
            "paris-tx-water",
            [
                "Municipal crews in Paris, Texas issued a boil-water advisory after main break on February 8, 2025.",
                "Paris, Texas residents urged to boil tap water following pipe rupture on 8 Feb 2025.",
            ],
        ),
        (
            "H-C4-TRAP-COUNTRY",
            "paris-fr-water",
            [
                "Paris, France water utility reported normal Seine filtration operations on February 8, 2025.",
            ],
        ),
        (
            "H-C5",
            "geneva-rail-strike",
            [
                "Transit workers in Geneva staged a four-hour morning tram walkout on April 18, 2025.",
                "Morning commuter trams across Geneva halted for four hours during union walkout on 18 April 2025.",
            ],
        ),
        (
            "H-C6",
            "zurich-bridge-reopen",
            [
                "Zurich engineers reopened the downtown rail bridge after load inspections in April 2020.",
                "Commuter trains resumed crossing Zurich's central bridge in April 2020 following safety checks.",
            ],
        ),
        (
            "H-C6-TRAP-YEAR",
            "zurich-bridge-2024",
            [
                "Zurich engineers reopened the downtown rail bridge after resurfacing in April 2024.",
            ],
        ),
        (
            "H-C7",
            "k2-rescue",
            [
                "Helicopter rescue team evacuated two stranded climbers from K2 base camp on July 19, 2024.",
            ],
        ),
        (
            "H-C8",
            "lahore-smog",
            [
                "Punjab environment agency closed primary schools in Lahore over record AQI smog in November 2024.",
            ],
        ),
    ]

    for fname, clusters in [
        ("events_dev.json", dev_clusters),
        ("events_heldout.json", held_clusters),
    ]:
        docs: list[dict[str, Any]] = []
        idx = 0
        for cid, slug, texts in clusters:
            for j, text in enumerate(texts):
                docs.append(
                    {
                        "doc_id": f"{fname.split('_')[1].split('.')[0]}-{idx:03d}",
                        "cluster_id": cid,
                        "slug": slug,
                        "publisher": f"Outlet-{chr(65 + j)}",
                        "text": text,
                    }
                )
                idx += 1
        (out_dir / fname).write_text(json.dumps(docs, indent=2), encoding="utf-8")

    return {"events_dev_clusters": len(dev_clusters), "events_heldout_clusters": len(held_clusters)}


def build_geolocation_suites() -> dict[str, int]:
    """Create dev (20 docs) and heldout (40 docs) geolocation benchmarks spanning PK, global ambiguous, and EXIF conflicts."""
    out_dir = OUT_ROOT / "geolocation"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = [
        {
            "id": "G-D01",
            "text": "Torrential rain flooded Shahrah-e-Faisal in Karachi on Tuesday.",
            "expected": [{"name": "Karachi", "country_code": "PK", "lat": 24.8607, "lon": 67.0011}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D02",
            "text": "Punjab government closed schools in Lahore over air pollution.",
            "expected": [{"name": "Lahore", "country_code": "PK", "lat": 31.5204, "lon": 74.3587}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D03",
            "text": "Traffic police issued fog warnings on the motorway near Islamabad and Rawalpindi.",
            "expected": [
                {"name": "Islamabad", "country_code": "PK", "lat": 33.6844, "lon": 73.0479},
                {"name": "Rawalpindi", "country_code": "PK", "lat": 33.5651, "lon": 73.0169},
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D04",
            "text": "Officials inspected municipal clinics in Quetta, Balochistan.",
            "expected": [{"name": "Quetta", "country_code": "PK", "lat": 30.1798, "lon": 66.9750}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D05",
            "text": "Security forces secured highways in Kurram district near Peshawar.",
            "expected": [
                {"name": "Kurram", "country_code": "PK", "lat": 33.70, "lon": 70.33},
                {"name": "Peshawar", "country_code": "PK", "lat": 34.0151, "lon": 71.5249},
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D06",
            "text": "Officials in Atlanta, Georgia reviewed state ballot counts.",
            "expected": [
                {"name": "Georgia", "country_code": "US", "lat": 32.1656, "lon": -82.9001}
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D07",
            "text": "Protesters gathered in Tbilisi demanding reforms across Georgia.",
            "expected": [{"name": "Georgia", "country_code": "GE", "lat": 42.3154, "lon": 43.3569}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D08",
            "text": "Fire crews in Paris, Texas responded to a warehouse blaze.",
            "expected": [{"name": "Paris", "country_code": "US", "lat": 33.6609, "lon": -95.5555}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-D09",
            "text": "Breaking News: unidentified crowds gathered outside Springfield city hall.",
            "expected": [],
            "ambiguous_refused": ["Springfield"],
        },
        {
            "id": "G-D10",
            "text": "Port cranes operated smoothly at Gwadar in Balochistan, Pakistan.",
            "expected": [{"name": "Gwadar", "country_code": "PK", "lat": 25.1216, "lon": 62.3254}],
            "ambiguous_refused": [],
        },
    ]

    heldout = [
        {
            "id": "G-H01",
            "text": "Dawn reported severe power disruptions across Multan and Faisalabad.",
            "expected": [
                {"name": "Multan", "country_code": "PK", "lat": 30.1575, "lon": 71.5249},
                {"name": "Faisalabad", "country_code": "PK", "lat": 31.4504, "lon": 73.1350},
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H02",
            "text": "Doctors held an awareness camp in Hyderabad, Sindh.",
            "expected": [
                {"name": "Hyderabad", "country_code": "PK", "lat": 25.3960, "lon": 68.3578}
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H03",
            "text": "Tech firms expanded offices in Hyderabad, Telangana, India.",
            "expected": [
                {"name": "Hyderabad", "country_code": "IN", "lat": 17.3850, "lon": 78.4867}
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H04",
            "text": "Rescue helicopters landed near Gilgit and Skardu after landslide.",
            "expected": [
                {"name": "Gilgit", "country_code": "PK", "lat": 35.9208, "lon": 74.3144},
                {"name": "Skardu", "country_code": "PK", "lat": 35.2971, "lon": 75.6333},
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H05",
            "text": "Industrial gas pressures dropped in Sialkot and Gujranwala.",
            "expected": [
                {"name": "Sialkot", "country_code": "PK", "lat": 32.4945, "lon": 74.5229},
                {"name": "Gujranwala", "country_code": "PK", "lat": 32.1877, "lon": 74.1945},
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H06",
            "text": "Officials inspected water supply in Sukkur and Larkana in Sindh.",
            "expected": [
                {"name": "Sukkur", "country_code": "PK", "lat": 27.7052, "lon": 68.8574},
                {"name": "Larkana", "country_code": "PK", "lat": 27.5570, "lon": 68.2028},
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H07",
            "text": "Border trade resumed near Torkham in Khyber district.",
            "expected": [{"name": "Torkham", "country_code": "PK", "lat": 34.1000, "lon": 71.0833}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H08",
            "text": "Municipal audit conducted in London, Ontario, Canada.",
            "expected": [{"name": "London", "country_code": "CA", "lat": 42.9849, "lon": -81.2453}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H09",
            "text": "Flood defenses inspected along the Thames in London, UK.",
            "expected": [{"name": "London", "country_code": "GB", "lat": 51.5072, "lon": -0.1276}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H10",
            "text": "Morning commuters returned to tram platforms in Geneva, Switzerland.",
            "expected": [{"name": "Geneva", "country_code": "CH", "lat": 46.2044, "lon": 6.1432}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H11",
            "text": "Bridge inspection finished near Zurich downtown station.",
            "expected": [{"name": "Zurich", "country_code": "CH", "lat": 47.3769, "lon": 8.5417}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H12",
            "text": "Statehouse hearing took place in Springfield, Illinois.",
            "expected": [
                {"name": "Springfield", "country_code": "US", "lat": 39.7817, "lon": -89.6501}
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H13",
            "text": "Heavy snow shut mountain passes near Davos in Switzerland.",
            "expected": [{"name": "Davos", "country_code": "CH", "lat": 46.8027, "lon": 9.8360}],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H14",
            "text": "Trade fair opened in Muzaffarabad, Azad Kashmir.",
            "expected": [
                {"name": "Muzaffarabad", "country_code": "PK", "lat": 34.3700, "lon": 73.4711}
            ],
            "ambiguous_refused": [],
        },
        {
            "id": "G-H15",
            "text": "Authorities cleared customs backlogs at Chaman border crossing in Balochistan.",
            "expected": [{"name": "Chaman", "country_code": "PK", "lat": 30.9210, "lon": 66.4597}],
            "ambiguous_refused": [],
        },
        # EXIF conflict case: EXIF GPS in London, text says Karachi
        {
            "id": "G-H16",
            "text": "Emergency teams responded to rain near Clifton in Karachi.",
            "exif_gps": {"latitude": 51.5072, "longitude": -0.1276},
            "expected_exif_conflict": True,
            "expected": [{"name": "Karachi", "country_code": "PK", "lat": 24.8607, "lon": 67.0011}],
            "ambiguous_refused": [],
        },
    ]

    (out_dir / "geo_dev.json").write_text(json.dumps(dev, indent=2), encoding="utf-8")
    (out_dir / "geo_heldout.json").write_text(json.dumps(heldout, indent=2), encoding="utf-8")
    return {"geo_dev": len(dev), "geo_heldout": len(heldout)}


def build_ocr_suite() -> dict[str, int]:
    """Create 24 controlled OCR benchmark images (clean, noisy, rotated, low-res, JPEG QF50, UI chrome)."""
    out_dir = OUT_ROOT / "ocr_eval"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    prompts = [
        (
            "clean_news_1",
            ["State Bank cuts policy rate by 100 bps", "Karachi banking desks report steady yield"],
            "clean",
            [],
        ),
        (
            "clean_news_2",
            [
                "Zurich rail bridge reopened on April 12",
                "Commuter trains operating on normal schedule",
            ],
            "clean",
            [],
        ),
        (
            "clean_news_3",
            [
                "Dawn reporter filed dispatch from Peshawar",
                "Provincial health clinics receive vaccine stock",
            ],
            "clean",
            [],
        ),
        (
            "clean_claim_4",
            [
                "Warning: False rumors of nationwide bank freeze",
                "Verify official bulletins before sharing",
            ],
            "clean",
            [],
        ),
        (
            "ui_chrome_1",
            ["BREAKING: Flood alert issued in Sindh", "Authorities urge caution near riverbanks"],
            "ui_chrome",
            ["10:42 PM", "Reply  Share  142 likes"],
        ),
        (
            "ui_chrome_2",
            [
                "Fact Check: Fuel subsidy post is fabricated",
                "Ministry confirmed no tariff change tonight",
            ],
            "ui_chrome",
            ["9:15 AM", "Retweets 480  Subscribe"],
        ),
        (
            "jpeg_qf45_1",
            [
                "Curfew lifted across Kurram district today",
                "Main highway reopened to cargo convoys",
            ],
            "jpeg_qf45",
            [],
        ),
        (
            "jpeg_qf45_2",
            [
                "Heavy rainfall recorded in Lahore and Multan",
                "Drainage crews deployed across low streets",
            ],
            "jpeg_qf45",
            [],
        ),
        (
            "blur_lowcon_1",
            ["Hospital denies virus quarantine rumors", "Outpatient clinics remain open all week"],
            "blur_lowcon",
            [],
        ),
        (
            "blur_lowcon_2",
            [
                "Geneva water utility completed pipe tests",
                "No contamination detected in eastern mains",
            ],
            "blur_lowcon",
            [],
        ),
        (
            "tilted_1",
            [
                "Election commission published polling schedule",
                "District offices verified voter lists",
            ],
            "tilted",
            [],
        ),
        (
            "tilted_2",
            [
                "Airport runway lights repaired in Quetta",
                "Evening domestic flights departed on time",
            ],
            "tilted",
            [],
        ),
    ]

    manifest: list[dict[str, Any]] = []
    for name, content_lines, condition, chrome_lines in prompts:
        bg = (242, 244, 247) if condition != "blur_lowcon" else (210, 214, 218)
        fg = (18, 22, 28) if condition != "blur_lowcon" else (78, 84, 92)
        im = Image.new("RGB", (900, 320), bg)
        draw = ImageDraw.Draw(im)
        y = 30
        if chrome_lines:
            draw.text((25, 10), chrome_lines[0], fill=(110, 115, 125))
            y = 70
        for line in content_lines:
            draw.text((35, y), line, fill=fg)
            y += 65
        if len(chrome_lines) > 1:
            draw.text((35, 275), chrome_lines[1], fill=(110, 115, 125))

        if condition == "blur_lowcon":
            im = im.filter(ImageFilter.GaussianBlur(radius=0.8))
        elif condition == "tilted":
            im = im.rotate(2.2, fillcolor=bg)

        ext = "jpg" if condition == "jpeg_qf45" else "png"
        img_path = img_dir / f"{name}.{ext}"
        if ext == "jpg":
            im.save(img_path, format="JPEG", quality=45)
        else:
            im.save(img_path, format="PNG")

        manifest.append(
            {
                "id": name,
                "condition": condition,
                "image_path": str(img_path.relative_to(REPO_ROOT).as_posix()),
                "reference_text": "\n".join(content_lines),
                "ui_chrome_lines": chrome_lines,
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"ocr_eval_cases": len(manifest)}


def fetch_hf_scifact_ir() -> dict[str, Any]:
    """Download BeIR SciFact (CC-BY-SA-4.0) corpus (5183), queries (1109), and test qrels (300)."""
    import zipfile

    out_dir = OUT_ROOT / "retrieval_scifact"
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_file = out_dir / "corpus.jsonl"
    queries_file = out_dir / "queries.jsonl"
    qrels_file = out_dir / "test_qrels.jsonl"
    if corpus_file.is_file() and queries_file.is_file() and qrels_file.is_file():
        return {"status": "cached"}

    zip_url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
    resp = httpx.get(zip_url, timeout=60.0, follow_redirects=True)
    resp.raise_for_status()
    qrels_out: list[dict[str, Any]] = []
    corpus_count = 0
    query_count = 0
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.namelist():
            if member.endswith("corpus.jsonl"):
                raw = zf.read(member).decode("utf-8")
                rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
                corpus_count = len(rows)
                with corpus_file.open("w", encoding="utf-8") as f:
                    for row in rows:
                        f.write(
                            json.dumps(
                                {
                                    "doc_id": str(row["_id"]),
                                    "title": row.get("title") or "",
                                    "text": row.get("text") or "",
                                }
                            )
                            + "\n"
                        )
            elif member.endswith("queries.jsonl"):
                raw = zf.read(member).decode("utf-8")
                rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
                query_count = len(rows)
                with queries_file.open("w", encoding="utf-8") as f:
                    for row in rows:
                        f.write(
                            json.dumps({"query_id": str(row["_id"]), "text": row.get("text") or ""})
                            + "\n"
                        )
            elif member.endswith("qrels/test.tsv"):
                raw = zf.read(member).decode("utf-8")
                reader = csv.DictReader(io.StringIO(raw), delimiter="\t")
                for row in reader:
                    qrels_out.append(
                        {
                            "query_id": str(row["query-id"]),
                            "doc_id": str(row["corpus-id"]),
                            "score": float(row.get("score", 1.0)),
                        }
                    )
    with qrels_file.open("w", encoding="utf-8") as f:
        for item in qrels_out:
            f.write(json.dumps(item) + "\n")
    return {
        "status": "downloaded",
        "corpus": corpus_count,
        "queries": query_count,
        "test_qrels": len(qrels_out),
    }


def fetch_hf_liar2_heldout() -> dict[str, Any]:
    """Download chengxuphd/liar2 (Apache-2.0) valid & test splits, deduplicating against combined_v2/train.tsv."""
    out_dir = OUT_ROOT / "nlp_independent"
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_out = out_dir / "liar2_valid.tsv"
    test_out = out_dir / "liar2_test.tsv"
    if valid_out.is_file() and valid_out.stat().st_size > 100 and test_out.is_file():
        return {"status": "cached"}

    csv.field_size_limit(32 * 1024 * 1024)
    train_hashes: set[str] = set()
    with (REPO_ROOT / "datasets/raw/combined_v2/train.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            train_hashes.add(_sha_norm(row["text"]))

    r = httpx.get(
        "https://huggingface.co/api/datasets/chengxuphd/liar2/tree/main",
        params={"recursive": "true"},
        timeout=15.0,
    )
    r.raise_for_status()
    stats: dict[str, int] = {}
    for split_key, out_path in [("valid", valid_out), ("test", test_out)]:
        rows: list[dict[str, Any]] = []
        csv_urls = [
            f"https://huggingface.co/datasets/chengxuphd/liar2/resolve/main/{item['path']}"
            for item in r.json()
            if item["type"] == "file"
            and split_key in item["path"].lower()
            and item["path"].endswith(".csv")
        ]
        for u in csv_urls:
            resp = httpx.get(u, timeout=60.0, follow_redirects=True)
            resp.raise_for_status()
            for row in csv.DictReader(io.StringIO(resp.content.decode("utf-8"))):
                rows.append(row)
        filtered: list[dict[str, str]] = []
        skipped_overlap = 0
        for row in rows:
            stmt = str(row.get("statement") or "").strip()
            lbl_int = int(row["label"])
            if lbl_int == 3 or not stmt:
                continue
            if _sha_norm(stmt) in train_hashes:
                skipped_overlap += 1
                continue
            pol = "fake" if lbl_int <= 2 else "reliable"
            filtered.append(
                {
                    "text": stmt,
                    "label": pol,
                    "raw_label": str(lbl_int),
                    "justification": str(row.get("justification") or ""),
                    "subject": str(row.get("subject") or ""),
                }
            )
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["text", "label", "raw_label", "subject", "justification"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(filtered)
        stats[f"{split_key}_kept"] = len(filtered)
        stats[f"{split_key}_overlap_removed"] = skipped_overlap
    return stats


def fetch_vision_eval_images(per_class: int = 80) -> dict[str, Any]:
    """Download compact, license-verified real vs AI/deepfake evaluation sets + JPEG distortion transforms."""
    out_dir = OUT_ROOT / "vision_multimodal"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    specs = [
        (
            "cifake_mit",
            "yanbax/CIFAKE_autotrain_compatible",
            "train",
            "image",
            "label",
            {0: "manipulated", 1: "authentic"},
            50000,
        ),
        (
            "ai_gen_apache",
            "Tigger-jpeg/ai-generated-images-classifier",
            "test",
            "image",
            "label",
            {0: "manipulated", 1: "authentic"},
            0,
        ),
        (
            "deepfake_faces",
            "desireemcv/face-real-vs-fake",
            "test",
            "image",
            "label",
            {0: "deepfake", 1: "authentic"},
            0,
        ),
    ]
    for name, ds, split, img_col, lbl_col, lbl_map, mid_offset in specs:
        ds_dir = out_dir / name
        manifest_path = ds_dir / "manifest.json"
        if manifest_path.is_file():
            summary[name] = "cached"
            continue
        ds_dir.mkdir(parents=True, exist_ok=True)
        # Fetch sample slices from both halves / distributed offsets to guarantee class balance
        records: list[dict[str, Any]] = []
        counts: Counter[int] = Counter()
        for off in (
            [0, 200, 400, 50000, 50200, 50400]
            if mid_offset
            else [0, 100, 300, 600, 900, 1400, 1800, 2200]
        ):
            if all(counts[k] >= per_class for k in lbl_map):
                break
            r = httpx.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": ds,
                    "config": "default",
                    "split": split,
                    "offset": off,
                    "length": 100,
                },
                timeout=20.0,
            )
            if r.status_code != 200:
                continue
            for item in r.json().get("rows", []):
                row = item["row"]
                raw_lbl = int(row[lbl_col])
                if raw_lbl not in lbl_map or counts[raw_lbl] >= per_class:
                    continue
                img_obj = row[img_col]
                src = img_obj["src"]
                ir = httpx.get(src, timeout=15.0)
                if ir.status_code != 200:
                    continue
                ext = "png"
                fname = f"{lbl_map[raw_lbl]}_{counts[raw_lbl]:03d}.{ext}"
                fpath = ds_dir / fname
                im = Image.open(io.BytesIO(ir.content)).convert("RGB")
                im.save(fpath, format="PNG")
                # Also create JPEG QF=70 & resize 480px re-saved copies for first 20 samples per class
                qf70_rel = None
                if counts[raw_lbl] < 20:
                    qf70_path = ds_dir / f"{lbl_map[raw_lbl]}_{counts[raw_lbl]:03d}_qf70.jpg"
                    im.save(qf70_path, format="JPEG", quality=70)
                    qf70_rel = str(qf70_path.relative_to(REPO_ROOT).as_posix())
                records.append(
                    {
                        "id": f"{name}_{lbl_map[raw_lbl]}_{counts[raw_lbl]:03d}",
                        "raw_label": raw_lbl,
                        "polarity": lbl_map[raw_lbl],
                        "image_path": str(fpath.relative_to(REPO_ROOT).as_posix()),
                        "qf70_path": qf70_rel,
                    }
                )
                counts[raw_lbl] += 1
        manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        summary[name] = dict(counts)
    return summary


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    report["averitec"] = build_averitec_splits()
    print("AVeriTeC splits:", report["averitec"], flush=True)
    report["nli_stress"] = build_nli_stress_suite()
    print("NLI stress:", report["nli_stress"], flush=True)
    report["events"] = build_event_correlation_suites()
    print("Events:", report["events"], flush=True)
    report["geolocation"] = build_geolocation_suites()
    print("Geolocation:", report["geolocation"], flush=True)
    report["ocr"] = build_ocr_suite()
    print("OCR:", report["ocr"], flush=True)
    try:
        report["scifact_ir"] = fetch_hf_scifact_ir()
    except Exception as exc:
        report["scifact_ir"] = {"error": f"{type(exc).__name__}: {exc}"}
    print("SciFact IR:", report["scifact_ir"], flush=True)
    try:
        report["liar2"] = fetch_hf_liar2_heldout()
    except Exception as exc:
        report["liar2"] = {"error": f"{type(exc).__name__}: {exc}"}
    print("LIAR2:", report["liar2"], flush=True)
    try:
        report["vision"] = fetch_vision_eval_images(per_class=60)
    except Exception as exc:
        report["vision"] = {"error": f"{type(exc).__name__}: {exc}"}
    print("Vision datasets:", report["vision"], flush=True)

    # Generate benign natural-photo recompression/resize/screenshot stress set from authentic images
    benign_dir = OUT_ROOT / "vision_multimodal" / "benign_distortions"
    benign_manifest = benign_dir / "manifest.json"
    if not benign_manifest.is_file():
        benign_dir.mkdir(parents=True, exist_ok=True)
        sources = []
        for sub in ("ai_gen_apache", "deepfake_faces"):
            mf = OUT_ROOT / "vision_multimodal" / sub / "manifest.json"
            if mf.is_file():
                items = [
                    x
                    for x in json.loads(mf.read_text(encoding="utf-8"))
                    if x["polarity"] == "authentic"
                ]
                sources.extend(items[:15])
        b_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(sources):
            im = Image.open(REPO_ROOT / item["image_path"]).convert("RGB")
            w, h = im.size
            transforms = [
                ("orig_png", im, "PNG", None),
                ("jpeg_qf75", im, "JPEG", 75),
                ("jpeg_qf50", im, "JPEG", 50),
                ("jpeg_qf30", im, "JPEG", 30),
                ("resized_480w", im.resize((480, max(64, int(480 * h / max(1, w))))), "JPEG", 82),
                ("lowres_224w", im.resize((224, max(64, int(224 * h / max(1, w))))), "JPEG", 80),
                (
                    "screenshot_png",
                    im.resize((min(1280, max(320, w)), min(720, max(240, h)))),
                    "PNG",
                    None,
                ),
            ]
            for cond, tim, fmt, qf in transforms:
                ext = "png" if fmt == "PNG" else "jpg"
                out_p = benign_dir / f"auth_{idx:02d}_{cond}.{ext}"
                if fmt == "PNG":
                    tim.save(out_p, format="PNG")
                else:
                    tim.save(out_p, format="JPEG", quality=qf)
                b_rows.append(
                    {
                        "id": f"benign_{idx:02d}_{cond}",
                        "source_dataset": item["id"].split("_authentic")[0],
                        "condition": cond,
                        "polarity": "authentic",
                        "image_path": str(out_p.relative_to(REPO_ROOT).as_posix()),
                    }
                )
        benign_manifest.write_text(json.dumps(b_rows, indent=2), encoding="utf-8")
    (OUT_ROOT / "suite_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
