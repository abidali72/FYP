import { Check, Copy, Download, ExternalLink } from "lucide-react";
import { useId, useState } from "react";
import { Badge, Button, type BadgeVariant } from "../../components/ui";
import type {
  ClaimVerificationStatus,
  EvidencePassage,
  FusionResult,
  EventClusterStance,
  EvidenceSourceType,
  EvidenceVerificationResult,
  NewsStanceHint,
  UrlExtractionSummary,
  VerificationSourceStatus,
} from "../../types";
import {
  isQuestionText,
  formatBytes,
  formatScorePercent,
  formatTimestamp,
} from "../../utils";
import { EventClusterGraph } from "./EventClusterGraph";

import { VerificationOverview } from "./VerificationOverview";
import { verificationVerdict, selectPassages } from "./verificationSummary";

function toSafeHttpUrl(rawUrl: string | null | undefined): string | null {
  if (!rawUrl) {
    return null;
  }
  try {
    const parsed = new URL(rawUrl.trim());
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

const SOURCE_STATUS_CONFIG: Record<
  VerificationSourceStatus,
  { label: string; variant: BadgeVariant }
> = {
  available: { label: "Available", variant: "success" },
  unavailable: { label: "Unavailable", variant: "neutral" },
  disabled: { label: "Disabled", variant: "outline" },
  error: { label: "Error", variant: "danger" },
};

const STANCE_CONFIG: Record<
  NewsStanceHint,
  { label: string; variant: BadgeVariant }
> = {
  corroborating: { label: "Corroborating", variant: "success" },
  contradicting: { label: "Contradicting", variant: "danger" },
  related: { label: "Related coverage", variant: "info" },
};

const CLAIM_STATUS_CONFIG: Record<
  ClaimVerificationStatus,
  { label: string; variant: BadgeVariant }
> = {
  supported: { label: "Supported", variant: "success" },
  contested: { label: "Disputed", variant: "warning" },
  refuted: { label: "Refuted", variant: "danger" },
  unverified: { label: "Unverified", variant: "neutral" },
};

const CLUSTER_STANCE_CONFIG: Record<
  EventClusterStance,
  { label: string; variant: BadgeVariant }
> = {
  corroborating: { label: "Corroborating", variant: "success" },
  contradicting: { label: "Contradicting", variant: "danger" },
  contested: { label: "Contested", variant: "warning" },
  related: { label: "Related event", variant: "info" },
};

const SOURCE_TYPE_LABELS: Record<EvidenceSourceType, string> = {
  fact_check: "Fact-check",
  wikipedia: "Wikipedia",
  news: "News",
};

function SourceStatusBadge({ status }: { status: VerificationSourceStatus }) {
  const cfg = SOURCE_STATUS_CONFIG[status] ?? {
    label: status,
    variant: "outline" as const,
  };
  return <Badge variant={cfg.variant}>{cfg.label}</Badge>;
}

function markdownText(text: string): string {
  return text
    .trim()
    .replace(/\s+/g, " ")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replace(/[\\`*_{}[\]()#+.!|~]/g, "\\$&");
}

function buildClientProofMarkdown(
  verification: EvidenceVerificationResult,
  claimText?: string,
): string {
  const verdict = verificationVerdict(verification, claimText).label;
  const lines = ["# Claim Investigation Report", ""];
  if (claimText) {
    lines.push(`**Submitted Claim:** ${markdownText(claimText)}`);
  }
  lines.push(
    `**Verdict:** ${verdict}`,
    "",
    "Review the cited passages and check whether the documents share an original source.",
    "",
  );
  if (verification.grounded_summary) {
    lines.push(
      "## Evidence Summary",
      markdownText(verification.grounded_summary),
      "",
    );
  }
  const eventClusters = verification.event_clusters ?? [];
  if (eventClusters.length > 0) {
    lines.push("## Detected Event Clusters");
    for (const cluster of eventClusters) {
      const refs = cluster.passage_ids
        .map((eid) => `[${markdownText(eid)}]`)
        .join(", ");
      const cohPart =
        cluster.coherence_score != null
          ? ` · Coherence: ${formatScorePercent(cluster.coherence_score)}`
          : "";
      const datePart = cluster.event_date
        ? ` · Date: ${markdownText(cluster.event_date)}`
        : "";
      lines.push(
        `- **Event #${cluster.cluster_id}: ${markdownText(cluster.label)}** (${cluster.stance}${datePart}${cohPart}; Passages: ${refs})`,
      );
      if (cluster.summary) {
        lines.push(`  > ${markdownText(cluster.summary)}`);
      }
    }
    lines.push("");
  }
  lines.push("## Evidence Citations");
  const passages = verification.evidence_passages ?? [];
  if (passages.length === 0) {
    lines.push("- No matching external evidence passages retrieved.");
  } else {
    for (const p of passages) {
      lines.push(
        `- **[${markdownText(p.id)}] ${markdownText(p.title)}** (${markdownText(p.publisher ?? p.provider)} · ${p.stance} · ${formatScorePercent(p.relevance_score)})`,
      );
      lines.push(`  > ${markdownText(p.snippet)}`);
      const source = toSafeHttpUrl(p.url);
      if (source) {
        lines.push(`  Source: <${source}>`);
      }
    }
  }
  return lines.join("\n");
}

function SourceLink({ url, title }: { url?: string | null; title: string }) {
  const safe = toSafeHttpUrl(url);
  return safe ? (
    <a
      href={safe}
      target="_blank"
      rel="noopener noreferrer"
      className="font-semibold"
    >
      {title} <ExternalLink size={13} className="inline" aria-hidden="true" />
    </a>
  ) : (
    <span className="font-semibold">{title}</span>
  );
}

function PassageList({
  passages,
  suffix,
}: {
  passages: EvidencePassage[];
  suffix: string;
}) {
  return (
    <ul className="divide-y divide-border-subtle">
      {passages.map((p) => {
        const stance = STANCE_CONFIG[p.stance] ?? STANCE_CONFIG.related;
        const type = SOURCE_TYPE_LABELS[p.source_type];
        return (
          <li
            id={`evidence-${p.id}${suffix}`}
            key={p.id}
            className="scroll-mt-24 py-3 space-y-1.5"
          >
            <div className="flex flex-wrap gap-2 items-center text-xs text-ink-muted">
              <Badge variant={stance.variant}>{stance.label}</Badge>
              <span>
                [{p.id}] {p.publisher || type}
              </span>
              {p.rating && <strong className="text-ink">{p.rating}</strong>}
              {p.published_at && <span>{formatTimestamp(p.published_at)}</span>}
            </div>
            <SourceLink url={p.url} title={p.title} />
            <details className="text-sm text-ink-secondary">
              <summary className="text-xs">Passage details</summary>
              {p.snippet?.trim() && p.snippet.trim() !== p.title?.trim() && (
                <p dir="auto" className="mt-2 leading-relaxed">
                  {p.snippet}
                </p>
              )}
              <div className="flex flex-wrap gap-3 mt-2 text-xs text-ink-muted">
                <span>
                  {type} · {p.provider}
                </span>
                <span>Relevance {formatScorePercent(p.relevance_score)}</span>
                {p.semantic_score != null && (
                  <span>BERT {formatScorePercent(p.semantic_score)}</span>
                )}
                {p.event_cluster != null && (
                  <a href={`#event-cluster-${p.event_cluster}${suffix}`}>
                    Event #{p.event_cluster}
                  </a>
                )}
              </div>
            </details>
          </li>
        );
      })}
    </ul>
  );
}

function ProviderCoverage({
  verification,
}: {
  verification: EvidenceVerificationResult;
}) {
  const { fact_check, claimbuster, news_coverage, knowledge_base } =
    verification;
  const providers = [
    { label: "Fact-checks", source: fact_check },
    { label: "News reports", source: news_coverage },
    { label: "Wikipedia", source: knowledge_base },
    { label: "ClaimBuster", source: claimbuster },
  ];
  return (
    <details className="verify-section">
      <summary>Source coverage</summary>
      <ul className="space-y-2">
        {providers.map(
          ({ label, source }) =>
            source && (
              <li
                key={label}
                className="flex items-center justify-between gap-2"
              >
                {label}
                <SourceStatusBadge status={source.status} />
              </li>
            ),
        )}
      </ul>
      {verification.evidence_passages?.length ? (
        <ProviderMatches verification={verification} />
      ) : null}
      {verification.cache_hit && (
        <p className="mt-3 text-ink-muted">Saved source results</p>
      )}
      {verification.grounded_summary && (
        <p className="mt-3 leading-relaxed text-ink-secondary" dir="auto">
          {verification.grounded_summary}
        </p>
      )}
    </details>
  );
}

// Older reports may contain provider results without ranked passages.
function ProviderMatches({
  verification,
}: {
  verification: EvidenceVerificationResult;
}) {
  const { fact_check, news_coverage, knowledge_base } = verification;
  const count =
    fact_check.matches.length +
    news_coverage.articles.length +
    (knowledge_base?.articles.length ?? 0);
  if (!count) return null;
  return (
    <details
      className="verify-section"
      open={!verification.evidence_passages?.length && count <= 3}
    >
      <summary>Related results ({count})</summary>
      <ul className="space-y-3">
        {fact_check.matches.map((match, i) => (
          <li key={i}>
            {match.title && match.claim_text !== match.title && (
              <p dir="auto">{match.claim_text}</p>
            )}
            <SourceLink
              url={match.review_url}
              title={match.title || match.claim_text}
            />
            <div className="flex flex-wrap gap-2 items-center text-ink-secondary">
              {match.publisher_name}
              {match.textual_rating && <Badge>{match.textual_rating}</Badge>}
            </div>
          </li>
        ))}
        {news_coverage.articles.map((article, i) => (
          <li key={i}>
            <SourceLink url={article.url} title={article.title} />
            {article.description && (
              <p dir="auto" className="text-ink-secondary">
                {article.description}
              </p>
            )}
            <div className="flex flex-wrap gap-2 items-center text-ink-secondary">
              {article.source_name}
              <Badge variant={STANCE_CONFIG[article.stance_hint].variant}>
                {STANCE_CONFIG[article.stance_hint].label}
              </Badge>
            </div>
          </li>
        ))}
        {knowledge_base?.articles.map((article, i) => (
          <li key={i}>
            <SourceLink url={article.url} title={article.title} />
            <p className="text-ink-secondary">{article.extract}</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

// Expand a hidden citation before the browser follows its fragment link.
function revealCitation(event: React.MouseEvent<HTMLElement>) {
  if (!(event.target instanceof Element)) return;
  const anchor = event.target.closest<HTMLAnchorElement>('a[href^="#"]');
  if (!anchor) return;
  const target = document.getElementById(anchor.hash.slice(1));
  if (!target || !event.currentTarget.contains(target)) return;
  const disclosure = target.closest("details");
  if (disclosure) disclosure.open = true;
}

export function VerificationEvidenceSection({
  urlExtraction,
  verification,
  claimText,
  proofMarkdown,
  model,
  media,
  partial,
  standalone,
}: {
  urlExtraction?: UrlExtractionSummary | null;
  verification?: EvidenceVerificationResult | null;
  claimText?: string;
  proofMarkdown?: string | null;
  model?: FusionResult | null;
  media?: string;
  partial?: boolean;
  standalone?: boolean;
}) {
  const [copiedProof, setCopiedProof] = useState(false);
  // Other input tabs stay mounted and may have the same citation IDs.
  const instance = useId();
  const suffix = standalone ? "" : `-${instance}`;
  const claims = verification?.claims ?? [];
  const passages = verification?.evidence_passages ?? [];
  const eventClusters = verification?.event_clusters ?? [];
  const question =
    claims.length === 1 && isQuestionText(claimText || claims[0].claim_text);
  const { highlighted, remaining } = selectPassages(verification);
  const resolvedProof = verification
    ? proofMarkdown || buildClientProofMarkdown(verification, claimText)
    : "";

  const handleCopyProof = () => {
    if (
      !resolvedProof ||
      typeof navigator === "undefined" ||
      !navigator.clipboard?.writeText
    ) {
      return;
    }
    void navigator.clipboard.writeText(resolvedProof).then(() => {
      setCopiedProof(true);
      window.setTimeout(() => setCopiedProof(false), 1800);
    });
  };

  const handleDownloadProof = () => {
    if (!resolvedProof || typeof document === "undefined") {
      return;
    }
    const blob = new Blob([resolvedProof], {
      type: "text/markdown;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "sentilliq-claim-investigation.md";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      className="verify-panel"
      onClick={revealCitation}
      aria-label="Verification results"
      id={standalone ? "assessment" : undefined}
    >
      <VerificationOverview
        verification={verification}
        claimText={claimText}
        model={model}
        media={media}
        partial={partial}
      />
      <div id={standalone ? "report-evidence" : undefined}>
        {urlExtraction && (
          <div className="verify-section">
            <SourceLink
              url={urlExtraction.final_url}
              title={urlExtraction.page_title || urlExtraction.final_url}
            />
            <details className="mt-1 text-xs text-ink-muted">
              <summary>Page details</summary>
              {urlExtraction.extracted_text_chars.toLocaleString()} characters ·{" "}
              {formatBytes(urlExtraction.content_length_bytes)} ·{" "}
              {urlExtraction.images_analyzed} of {urlExtraction.images_found}{" "}
              images checked
            </details>
          </div>
        )}
        {claims.length > 0 ? (
          <details
            className="verify-section"
            open={
              claims.length <= 3 &&
              claims.every((c) => c.claim_text.length <= 260)
            }
          >
            <summary>
              {question
                ? "Question"
                : claims.length === 1
                  ? "Claim checked"
                  : `Claims (${claims.length})`}
            </summary>
            <ol className="divide-y divide-border-subtle">
              {claims.map((claim, i) => {
                const config =
                  CLAIM_STATUS_CONFIG[claim.status] ??
                  CLAIM_STATUS_CONFIG.unverified;
                return (
                  <li key={i} className="py-2 first:pt-0 last:pb-0">
                    <div className="flex flex-wrap gap-2 items-baseline">
                      {(claims.length > 1 ||
                        !verification?.overall_verdict) && (
                        <Badge variant={config.variant}>{config.label}</Badge>
                      )}
                      <span
                        dir="auto"
                        className="flex-1 basis-52 leading-relaxed"
                      >
                        {claim.claim_text}
                      </span>
                      <div className="flex flex-wrap gap-2">
                        {claim.evidence_ids
                          .filter((id) => passages.some((p) => p.id === id))
                          .map((id) => (
                            <a
                              href={`#evidence-${id}${suffix}`}
                              key={id}
                              aria-label={`Evidence ${id}`}
                              className="font-mono text-xs"
                            >
                              [{id}]
                            </a>
                          ))}
                      </div>
                    </div>
                    {claim.rationale && (
                      <details className="mt-1 text-ink-secondary">
                        <summary className="text-xs">Why this result?</summary>
                        <p className="mt-2">{claim.rationale}</p>
                      </details>
                    )}
                  </li>
                );
              })}
            </ol>
          </details>
        ) : (
          claimText && (
            <p className="verify-section" dir="auto">
              {claimText}
            </p>
          )
        )}
        {passages.length > 0 ? (
          <div className="verify-section">
            <h4 className="font-semibold">Evidence ({passages.length})</h4>
            <PassageList passages={highlighted} suffix={suffix} />
            {remaining.length > 0 && (
              <details className="border-t border-border-subtle pt-3">
                <summary className="text-accent">
                  More evidence ({remaining.length})
                </summary>
                <PassageList passages={remaining} suffix={suffix} />
              </details>
            )}
          </div>
        ) : (
          verification && <ProviderMatches verification={verification} />
        )}
        {eventClusters.length > 0 && (
          <details className="verify-section">
            <summary>Detected event clusters ({eventClusters.length})</summary>
            <div className="space-y-3">
              <EventClusterGraph
                suffix={suffix}
                claims={claims}
                clusters={eventClusters}
                passages={passages}
                claimText={claimText}
              />
              <ul className="space-y-2">
                {eventClusters.map((cluster) => {
                  const clusterCfg =
                    CLUSTER_STANCE_CONFIG[cluster.stance] ??
                    CLUSTER_STANCE_CONFIG.related;
                  return (
                    <li
                      key={cluster.cluster_id}
                      id={`event-cluster-${cluster.cluster_id}${suffix}`}
                      className="scroll-mt-20 rounded-lg border border-border-subtle bg-elevated/35 p-3"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="verification-event min-w-0 flex-1 space-y-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <Badge variant="info" className="tabular-nums">
                              Event #{cluster.cluster_id}
                            </Badge>
                            <Badge variant={clusterCfg.variant}>
                              {clusterCfg.label}
                            </Badge>
                            {cluster.event_date && (
                              <Badge
                                variant="outline"
                                className="font-mono tabular-nums"
                              >
                                {cluster.event_date}
                              </Badge>
                            )}
                          </div>
                          <p className="font-semibold text-ink">
                            {cluster.label}
                          </p>
                        </div>
                        <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                          <Badge variant="outline" className="tabular-nums">
                            {cluster.source_count}{" "}
                            {cluster.source_count === 1 ? "source" : "sources"}
                          </Badge>
                          {cluster.coherence_score != null && (
                            <Badge variant="neutral" className="tabular-nums">
                              Coherence{" "}
                              {formatScorePercent(cluster.coherence_score)}
                            </Badge>
                          )}
                        </div>
                      </div>
                      {cluster.summary && (
                        <p className="mt-1.5 leading-relaxed text-ink-secondary">
                          {cluster.summary}
                        </p>
                      )}
                      <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-ink-muted">
                        {cluster.publishers.length > 0 && (
                          <span>Sources: {cluster.publishers.join(", ")}</span>
                        )}
                        {cluster.passage_ids.map((eid) => (
                          <a
                            key={eid}
                            href={`#evidence-${eid}${suffix}`}
                            className="inline-flex"
                          >
                            <Badge
                              variant="outline"
                              className="tabular-nums hover:underline"
                            >
                              [{eid}]
                            </Badge>
                          </a>
                        ))}
                      </div>
                    </li>
                  );
                })}
              </ul>
            </div>
          </details>
        )}
        {verification && <ProviderCoverage verification={verification} />}
        {resolvedProof && (
          <div className="verify-section verify-actions">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={handleCopyProof}
              leftIcon={copiedProof ? <Check size={15} /> : <Copy size={15} />}
            >
              {copiedProof ? "Copied report" : "Copy report"}
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={handleDownloadProof}
              leftIcon={<Download size={15} />}
            >
              Download .md
            </Button>
          </div>
        )}
      </div>
    </section>
  );
}
