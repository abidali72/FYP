import { ScanEye } from "lucide-react";
import type { EvidenceVerificationResult, FusionResult } from "../../types";
import { formatScorePercent } from "../../utils";
import { verificationVerdict } from "./verificationSummary";
import "./VerificationOverview.css";

function EvidenceBreakdown({
  verification,
}: {
  verification: EvidenceVerificationResult;
}) {
  const claims = verification.claims ?? [];
  const passages = verification.evidence_passages ?? [];
  const claim = claims[0];
  const multiple = claims.length > 1;
  // A passage can be relevant without qualifying as evidence for a verdict.
  // Use the server's claim counts whenever available.
  const groups = multiple
    ? [
        {
          name: "Supported",
          tone: "positive",
          count: claims.filter((c) => c.status === "supported").length,
        },
        {
          name: "Refuted",
          tone: "negative",
          count: claims.filter((c) => c.status === "refuted").length,
        },
        {
          name: "Disputed",
          tone: "mixed",
          count: claims.filter((c) => c.status === "contested").length,
        },
        {
          name: "Unverified",
          tone: "neutral",
          count: claims.filter((c) => c.status === "unverified").length,
        },
      ]
    : [
        {
          name: "Supporting",
          tone: "positive",
          count:
            claim?.supporting_count ??
            passages.filter((p) => p.stance === "corroborating").length,
        },
        {
          name: "Contradicting",
          tone: "negative",
          count:
            claim?.contradicting_count ??
            passages.filter((p) => p.stance === "contradicting").length,
        },
        {
          name: "Context only",
          tone: "neutral",
          count:
            claim?.related_count ??
            passages.filter((p) => p.stance === "related").length,
        },
      ];
  const visible = groups.filter((group) => group.count > 0);
  const total = visible.reduce((sum, group) => sum + group.count, 0);
  if (!total) return null;
  return (
    <div className="verify-breakdown">
      <p className="verify-kicker">
        {multiple
          ? `${total} claims checked`
          : `${total} evidence ${total === 1 ? "passage" : "passages"}`}
      </p>
      <div className="verify-track" aria-hidden="true">
        {visible.map((group) => (
          <span
            data-tone={group.tone}
            key={group.name}
            style={{ flex: group.count }}
          />
        ))}
      </div>
      <ul>
        {visible.map((group) => (
          <li key={group.name} data-tone={group.tone}>
            <span>{group.name}</span>
            <strong>{group.count}</strong>
            {multiple && (
              <span className="verify-percent">
                {formatScorePercent(group.count / total, 0)}
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function VerificationOverview({
  verification,
  claimText,
  model,
  media,
  partial,
}: {
  verification?: EvidenceVerificationResult | null;
  claimText?: string;
  model?: FusionResult | null;
  media?: string;
  partial?: boolean;
}) {
  const {
    label,
    icon: Icon,
    tone,
    reason,
  } = verificationVerdict(verification, claimText);
  const score = model?.overall_risk_score;
  const hasRisk =
    score != null && Number.isFinite(score) && score >= 0 && score <= 1;
  const tier = model?.risk_tier;
  const verdict = verification?.overall_verdict;
  const clearAnswer = (() => {
    if (!verification || verification.status === "unavailable") return null;
    if (verdict === "supported")
      return { text: "Likely True", tone: "positive" };
    if (verdict === "refuted")
      return { text: "Likely False / Fake", tone: "negative" };
    if (verdict === "partially_supported")
      return { text: "Partially True", tone: "mixed" };
    if (verdict === "contested") return { text: "Disputed", tone: "mixed" };
    if (hasRisk && tier === "high") {
      return { text: "Likely Misleading (AI model)", tone: "negative" };
    }
    if (hasRisk && tier === "low") {
      return { text: "Appears Credible (AI model)", tone: "positive" };
    }
    return { text: "Not Yet Confirmed", tone: "neutral" };
  })();
  return (
    <header className="verify-overview">
      <div className="verify-top">
        <div className="verify-finding" data-tone={tone}>
          <div className="verify-symbol">
            <Icon size={30} aria-hidden="true" />
          </div>
          <div>
            <div className="verify-kicker-row">
              <p className="verify-kicker">Claim verification</p>
              {clearAnswer && (
                <span
                  className="verify-answer-pill"
                  data-tone={clearAnswer.tone}
                >
                  {clearAnswer.text}
                </span>
              )}
            </div>
            <h3 aria-live="polite">{label}</h3>
            <p className="verify-reason" dir="auto">
              {reason}
            </p>
            {(verification?.status === "partial" || partial) && (
              <p className="verify-limited">
                {verification?.status === "partial"
                  ? "Some external checks were unavailable."
                  : "Some analysis checks were unavailable."}
              </p>
            )}
          </div>
        </div>
        {verification && verification.status !== "unavailable" && (
          <EvidenceBreakdown verification={verification} />
        )}
      </div>
      {(hasRisk || media) && (
        <div className="verify-signals">
          {hasRisk && (
            <div
              data-tone={
                tier === "high"
                  ? "negative"
                  : tier === "moderate"
                    ? "mixed"
                    : tier === "low"
                      ? "positive"
                      : "neutral"
              }
            >
              <div className="verify-risk">
                <strong>Model risk</strong>
                <div className="verify-track" aria-hidden="true">
                  <span style={{ width: `${100 * score}%` }} />
                </div>
                <b>
                  {formatScorePercent(score, 0)}
                  {tier && tier !== "inconclusive" && ` · ${tier}`}
                </b>
              </div>
              <p>
                Higher scores indicate more warning signs in the content. Check
                the sources for accuracy.
              </p>
            </div>
          )}
          {media && (
            <div className="verify-media">
              <ScanEye size={20} aria-hidden="true" />
              <div>
                <strong>Visual check</strong>
                <p>{media}</p>
              </div>
            </div>
          )}
        </div>
      )}
    </header>
  );
}
