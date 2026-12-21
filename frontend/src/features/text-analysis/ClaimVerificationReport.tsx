import { ArrowRight } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { BaseMapViewport } from "../../components/map/BaseMapViewport";
import type { FactVerifyResponse } from "../../types";
import { isQuestionText, isValidCoordinatePair } from "../../utils";
import { VerificationEvidenceSection } from "../results/VerificationEvidenceSection";

export function ClaimVerificationReport({
  result,
}: {
  result: FactVerifyResponse;
}) {
  const [selectedLocationIdx, setSelectedLocationIdx] = useState<number | null>(
    null,
  );
  const isQuestion = isQuestionText(result.claim);
  const validGeoLocations = (result.geolocation?.locations ?? []).filter(
    (location) => isValidCoordinatePair(location.latitude, location.longitude),
  );

  return (
    <section aria-labelledby="claim-results-heading" className="space-y-4">
      <div className="aw-claim">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 id="claim-results-heading" className="aw-kicker">
            {isQuestion ? "Question report" : "Claim report"}
          </h2>
          <div className="flex flex-wrap items-center gap-4">
            {result.analysis?.analysis_id && (
              <Link
                to={`/results/${result.analysis.analysis_id}`}
                className="inline-flex items-center gap-1 text-sm font-medium text-accent hover:underline"
              >
                Open full results report
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </Link>
            )}
            <a
              href="#text-analysis-input"
              className="text-sm font-medium text-accent hover:underline"
            >
              Back to editor ↑
            </a>
          </div>
        </div>
      </div>

      <VerificationEvidenceSection
        verification={result.verification}
        claimText={result.claim}
        proofMarkdown={result.proof_markdown}
      />

      {validGeoLocations.length > 0 && (
        <details className="report-fold">
          <summary>
            Map of places mentioned ({validGeoLocations.length})
          </summary>
          <BaseMapViewport
            locations={validGeoLocations}
            selectedIndex={selectedLocationIdx}
            onSelectLocation={setSelectedLocationIdx}
            onResetSelection={() => setSelectedLocationIdx(null)}
          />
        </details>
      )}
    </section>
  );
}
