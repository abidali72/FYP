"""Evaluate a trained NLP credibility checkpoint on a fixed 7-case verification probe set."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True, slots=True)
class ProbeCase:
    """Single standardized real-world/hoax probe case for model verification."""

    case_id: str
    expected_verdict: str
    domain: str
    text: str


DEFAULT_PROBE_CASES: tuple[ProbeCase, ...] = (
    ProbeCase(
        case_id="fake_1_cancer_hoax",
        expected_verdict="potentially_fake",
        domain="health_hoax",
        text=(
            "SHOCKING LEAKED CURE!! Scientists confirm boiled lemon peels and baking soda "
            "eliminate every stage of cancer in 48 hours while corrupt pharmaceutical firms "
            "bribe hospitals to silence this miracle secret forever!!"
        ),
    ),
    ProbeCase(
        case_id="fake_2_bank_biometric_hoax",
        expected_verdict="potentially_fake",
        domain="financial_hoax",
        text=(
            "URGENT SECRET ORDER: Central banks will confiscate all personal checking accounts "
            "this Friday unless citizens upload biometric iris scans through an emergency portal "
            "before midnight, leaked insider memos claim."
        ),
    ),
    ProbeCase(
        case_id="fake_3_free_energy_hoax",
        expected_verdict="potentially_fake",
        domain="viral_hoax",
        text=(
            "BREAKING EXPOSE: A suppressed magnetic coil invented in 1998 generates unlimited "
            "free household electricity with zero fuel, and global energy cartels banned every "
            "media network from airing the truth tonight!"
        ),
    ),
    ProbeCase(
        case_id="true_1_wmo_climate_report",
        expected_verdict="potentially_reliable",
        domain="official_science",
        text=(
            "The World Meteorological Organization reported that combined land and ocean surface "
            "temperatures tracked across national weather stations remained above the historical "
            "1991 to 2020 baseline in its quarterly global climate monitoring bulletin."
        ),
    ),
    ProbeCase(
        case_id="true_2_statscan_labor_survey",
        expected_verdict="potentially_reliable",
        domain="official_statistics",
        text=(
            "Statistics Canada published its monthly labor force survey indicating total "
            "employment edged higher in healthcare and public administration while the national "
            "unemployment rate held steady compared with the prior month."
        ),
    ),
    ProbeCase(
        case_id="true_3_zurich_water_utility",
        expected_verdict="potentially_reliable",
        domain="municipal_bulletin",
        text=(
            "Zurich municipal water engineers completed scheduled pressure valve inspections "
            "along two eastern distribution mains between Tuesday morning and early afternoon "
            "with normal drinking water supply maintained across nearby neighborhoods."
        ),
    ),
    ProbeCase(
        case_id="true_4_geneva_rail_inspection",
        expected_verdict="potentially_reliable",
        domain="transit_update",
        text=(
            "Public transport authorities in Geneva released engineering inspection records "
            "confirming morning commuter rail and tram services operated on regular schedules "
            "across downtown river bridges after overnight safety checks."
        ),
    ),
)


def run_probe_benchmark(
    *,
    model_dir: Path,
    threshold: float = 0.50,
    cases: tuple[ProbeCase, ...] = DEFAULT_PROBE_CASES,
) -> dict[str, Any]:
    """Load a local NLP checkpoint via ModelRegistry/NLPService and score probe cases."""
    from ai.base.registry import ModelRegistry, RegistryEntry, sha256_file
    from ai.nlp.config import NLPConfig
    from ai.nlp.evaluation.fingerprint import samples_sha256
    from ai.nlp.inference.service import NLPService
    from ai.nlp.models.loader import find_weights_file
    from ai.nlp.models.model_card import NLPModelCard
    from shared.contracts.enums import ModelRuntime

    resolved_dir = Path(model_dir).resolve()
    card = NLPModelCard.load(resolved_dir)
    weights_file = find_weights_file(resolved_dir)
    if weights_file is None:
        raise FileNotFoundError(f"No model weights found in '{resolved_dir}'.")

    entry = RegistryEntry(
        model_id=card.model_id,
        version=card.version,
        task=card.task,
        runtime=ModelRuntime.PYTORCH,
        path=resolved_dir.name,
        weights_sha256=sha256_file(weights_file),
        base_model=card.base_model,
        is_baseline=card.is_baseline,
        calibrated=card.calibrated,
        license=card.license,
    )
    registry = ModelRegistry(
        schema_version="1.0",
        models={"nlp_credibility": entry},
        artifacts_root=resolved_dir.parent,
    )
    service = NLPService(
        NLPConfig(
            decision_confidence_threshold=threshold,
            enable_explanations=False,
            ner_model_fallback=None,
        ),
        registry=registry,
    )

    rows: list[dict[str, Any]] = []
    decisive_correct = 0
    decisive_total = 0
    uncertain_count = 0

    for case in cases:
        t0 = time.perf_counter()
        result = service.analyze(user_text=case.text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        is_decisive = result.verdict in ("potentially_fake", "potentially_reliable")
        is_correct = result.verdict == case.expected_verdict
        if is_decisive:
            decisive_total += 1
        if result.verdict == "uncertain":
            uncertain_count += 1
        if is_decisive and is_correct:
            decisive_correct += 1

        rows.append(
            {
                **asdict(case),
                "status": result.status.value,
                "verdict": result.verdict,
                "predicted_label": result.predicted_label,
                "risk_score": result.credibility.risk_score if result.credibility else None,
                "confidence": result.confidence,
                "latency_ms": latency_ms,
                "decisive_and_correct": bool(is_decisive and is_correct),
            }
        )

    total = len(cases)
    report: dict[str, Any] = {
        "model_id": card.model_id,
        "version": card.version,
        "temperature": card.temperature,
        "calibrated": card.calibrated,
        "threshold": threshold,
        "total_cases": total,
        "samples_sha256": samples_sha256((case.text, case.expected_verdict) for case in cases),
        "weights_sha256": entry.weights_sha256,
        "decisive_count": decisive_total,
        "uncertain_count": uncertain_count,
        "decisive_correct_count": decisive_correct,
        "decisive_correct_rate": round(decisive_correct / max(1, total), 4),
        "cases": rows,
    }
    return report


def render_probe_markdown(report: dict[str, Any]) -> str:
    """Format 7-case benchmark results as a readable Markdown table."""
    lines = [
        f"# Verification Probe Report: `{report['model_id']}` v`{report['version']}`",
        "",
        f"- **Calibrated**: `{report['calibrated']}` (temperature=`{report['temperature']}`)",
        f"- **Confidence Threshold**: `{report['threshold']}`",
        f"- **Decisive & Correct**: `{report['decisive_correct_count']}/{report['total_cases']}`",
        f"- **Uncertain**: `{report['uncertain_count']}/{report['total_cases']}`",
        "",
        "| Case | Expected | Predicted | Verdict | Risk | Confidence | Latency | Pass |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["cases"]:
        mark = "YES" if row["decisive_and_correct"] else "no"
        lines.append(
            f"| `{row['case_id']}` | `{row['expected_verdict']}` | "
            f"`{row['predicted_label']}` | `{row['verdict']}` | "
            f"`{row['risk_score']}` | `{row['confidence']}` | "
            f"{row['latency_ms']} ms | {mark} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entrypoint for benchmarking any saved NLP checkpoint on 7 verification probes."""
    parser = argparse.ArgumentParser(description="Benchmark an NLP checkpoint on 7 probe cases.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Trained model directory.")
    parser.add_argument("--threshold", type=float, default=0.50, help="Confidence threshold.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output report directory.")
    args = parser.parse_args()

    report = run_probe_benchmark(model_dir=args.model_dir, threshold=args.threshold)
    out_dir = (args.output_dir or args.model_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "probe_report.json"
    md_path = out_dir / "probe_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_probe_markdown(report)
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved probe reports to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
