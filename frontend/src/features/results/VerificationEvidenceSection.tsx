import {
  BookOpen,
  Check,
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  Globe,
  Layers,
  Newspaper,
  ShieldCheck,
} from "lucide-react";
import { useState } from "react";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  type BadgeVariant,
} from "../../components/ui";
import type {
  ClaimVerificationStatus,
  EventClusterStance,
  EvidenceSourceType,
  EvidenceVerdict,
  EvidenceVerificationResult,
  NewsStanceHint,
  UrlExtractionSummary,
  VerificationSourceStatus,
} from "../../types";
import {
  formatBytes,
  formatScorePercent,
  formatTimestamp,
  isQuestionText,
} from "../../utils";
import { EventClusterGraph } from "./EventClusterGraph";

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

const VERDICT_CONFIG: Record<
  EvidenceVerdict,
  { label: string; variant: BadgeVariant }
> = {
  supported: { label: "Corroborated", variant: "success" },
  partially_supported: { label: "Partially supported", variant: "info" },
  contested: { label: "Contested evidence", variant: "warning" },
  refuted: { label: "Contradicted / Refuted", variant: "danger" },
  unverified: { label: "Unverified externally", variant: "neutral" },
};

const CLAIM_STATUS_CONFIG: Record<
  ClaimVerificationStatus,
  { label: string; variant: BadgeVariant }
> = {
  supported: { label: "Supported", variant: "success" },
  contested: { label: "Contested", variant: "warning" },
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

function formatNewsProviderName(provider: string | null | undefined): string {
  if (provider === "gdelt") {
    return "GDELT Open News";
  }
  if (provider === "google_news_rss") {
    return "Google News RSS";
  }
  if (provider === "newsapi") {
    return "NewsAPI";
  }
  if (provider === "publisher_rss") {
    return "Publisher news feeds";
  }
  return "News coverage cross-check";
}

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
  const verdict =
    VERDICT_CONFIG[verification.overall_verdict ?? "unverified"]?.label ??
    "Unverified";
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

export function VerificationEvidenceSection({
  urlExtraction,
  verification,
  claimText,
  proofMarkdown,
}: {
  urlExtraction?: UrlExtractionSummary | null;
  verification?: EvidenceVerificationResult | null;
  claimText?: string;
  proofMarkdown?: string | null;
}) {
  const [copiedProof, setCopiedProof] = useState(false);

  if (!urlExtraction && !verification) {
    return null;
  }

  const safeSubmittedUrl = toSafeHttpUrl(urlExtraction?.final_url);
  const claims = verification?.claims ?? [];
  const passages = verification?.evidence_passages ?? [];
  const eventClusters = verification?.event_clusters ?? [];
  const knowledge = verification?.knowledge_base ?? null;
  const hasRagBreakdown = passages.length > 0 || claims.length > 0;
  const overallVerdict = verification?.overall_verdict ?? "unverified";
  const isQuestionInquiry = Boolean(claimText && isQuestionText(claimText));
  const verdictCfg =
    isQuestionInquiry && overallVerdict === "unverified" && passages.length > 0
      ? { label: "Reference answer", variant: "info" as BadgeVariant }
      : (VERDICT_CONFIG[overallVerdict] ?? VERDICT_CONFIG.unverified);

  const supportingCount = passages.filter(
    (p) => p.stance === "corroborating",
  ).length;
  const contradictingCount = passages.filter(
    (p) => p.stance === "contradicting",
  ).length;
  const relatedCount = passages.filter((p) => p.stance === "related").length;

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
    <div className="space-y-6">
      {urlExtraction && (
        <Card>
          <CardHeader>
            <div className="min-w-0">
              <CardTitle className="flex items-center gap-2">
                <Globe className="h-4 w-4 text-accent" aria-hidden="true" />
                Fetched webpage article
              </CardTitle>
              <CardDescription>
                Extracted prose and raster imagery from the submitted URL.
              </CardDescription>
            </div>
            <Badge variant="outline">{urlExtraction.content_type}</Badge>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <dl className="grid gap-3 rounded-lg border border-border-subtle bg-elevated/35 p-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="min-w-0 sm:col-span-2">
                <dt className="text-ink-muted">Source URL</dt>
                <dd className="mt-0.5 truncate font-medium text-ink">
                  {safeSubmittedUrl ? (
                    <a
                      href={safeSubmittedUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-accent hover:text-accent-hover hover:underline"
                    >
                      <span className="truncate">
                        {urlExtraction.page_title || urlExtraction.final_url}
                      </span>
                      <ExternalLink
                        className="h-3 w-3 shrink-0"
                        aria-hidden="true"
                      />
                    </a>
                  ) : (
                    <span>
                      {urlExtraction.page_title || urlExtraction.final_url}
                    </span>
                  )}
                </dd>
              </div>
              <div>
                <dt className="text-ink-muted">Extracted text</dt>
                <dd className="mt-0.5 font-mono tabular-nums font-medium text-ink">
                  {urlExtraction.extracted_text_chars.toLocaleString()} chars ·{" "}
                  {formatBytes(urlExtraction.content_length_bytes)}
                </dd>
              </div>
              <div>
                <dt className="text-ink-muted">Page images inspected</dt>
                <dd className="mt-0.5 font-mono tabular-nums font-medium text-ink">
                  {urlExtraction.images_analyzed} analyzed (
                  {urlExtraction.images_found} found)
                </dd>
              </div>
            </dl>
          </CardContent>
        </Card>
      )}

      {verification && (
        <Card className="verification-panel">
          <CardHeader className="verification-head">
            <div className="min-w-0">
              <CardTitle className="flex items-center gap-2">
                <ShieldCheck
                  className="h-4 w-4 text-accent"
                  aria-hidden="true"
                />
                Fact-check and news verification
              </CardTitle>
              <CardDescription>
                {verification.status_reason ||
                  "Compare the claims with news reports, reference articles and published fact-checks."}
              </CardDescription>
            </div>
            <div className="verification-tools flex flex-wrap items-center gap-2">
              <div className="verification-status contents">
                {hasRagBreakdown && (
                  <Badge variant={verdictCfg.variant}>{verdictCfg.label}</Badge>
                )}
                {verification.cache_hit && (
                  <Badge variant="outline">Cached</Badge>
                )}
                <Badge
                  variant={
                    verification.status === "completed"
                      ? "success"
                      : verification.status === "partial"
                        ? "warning"
                        : "neutral"
                  }
                  className="capitalize"
                >
                  {verification.status}
                </Badge>
              </div>
              {resolvedProof && (
                <div className="verification-actions contents">
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={handleCopyProof}
                    leftIcon={
                      copiedProof ? (
                        <Check
                          className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400"
                          aria-hidden="true"
                        />
                      ) : (
                        <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      )
                    }
                  >
                    {copiedProof ? "Copied report" : "Copy report"}
                  </Button>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={handleDownloadProof}
                    leftIcon={
                      <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    }
                  >
                    Download .md
                  </Button>
                </div>
              )}
            </div>
          </CardHeader>

          <CardContent className="verification-body space-y-5 text-xs">
            {/* Grounded RAG Synthesis */}
            {verification.grounded_summary && (
              <div className="verification-summary rounded-lg border border-accent/25 bg-elevated/60 p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="flex items-center gap-1.5 font-semibold text-ink">
                    <CheckCircle2
                      className="h-3.5 w-3.5 text-accent"
                      aria-hidden="true"
                    />
                    Evidence-grounded synthesis
                  </p>
                  <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums text-ink-secondary">
                    {verification.evidence_confidence != null && (
                      <span>
                        Legacy evidence score:{" "}
                        <strong className="font-semibold text-ink">
                          {formatScorePercent(verification.evidence_confidence)}
                        </strong>
                      </span>
                    )}
                    {verification.processing_ms != null && (
                      <span>{verification.processing_ms} ms</span>
                    )}
                  </div>
                </div>
                <p className="mt-1.5 leading-relaxed text-ink-secondary">
                  {verification.grounded_summary}
                </p>
                {passages.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-border-subtle pt-2.5 text-[11px]">
                    <Badge variant="success" className="tabular-nums">
                      {supportingCount} supporting
                    </Badge>
                    <Badge variant="danger" className="tabular-nums">
                      {contradictingCount} contradicting
                    </Badge>
                    <Badge variant="info" className="tabular-nums">
                      {relatedCount} related context
                    </Badge>
                  </div>
                )}
              </div>
            )}

            {/* Claim-by-claim RAG Evaluation */}
            {claims.length > 0 && (
              <div className="space-y-2.5">
                <div className="verification-heading flex items-center justify-between gap-2">
                  <h4 className="font-semibold text-ink">
                    Extracted claims ({claims.length})
                  </h4>
                  <span className="text-[11px] text-ink-muted">
                    Each claim is scored and matched to the evidence
                  </span>
                </div>
                <ul className="space-y-2">
                  {claims.map((claim, idx) => {
                    const cCfg =
                      CLAIM_STATUS_CONFIG[claim.status] ??
                      CLAIM_STATUS_CONFIG.unverified;
                    return (
                      <li
                        key={`${claim.claim_text.slice(0, 32)}-${idx}`}
                        className="rounded-lg border border-border-subtle p-3"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <p className="verification-claim flex-1 font-medium text-ink">
                            &ldquo;{claim.claim_text}&rdquo;
                          </p>
                          <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                            <Badge variant="outline" className="tabular-nums">
                              Check-worthy{" "}
                              {formatScorePercent(claim.check_worthiness)}
                            </Badge>
                            <Badge variant={cCfg.variant}>{cCfg.label}</Badge>
                          </div>
                        </div>
                        <p className="mt-1.5 text-ink-secondary">
                          {claim.rationale}
                        </p>
                        <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-ink-muted">
                          <span className="verification-counts font-mono tabular-nums">
                            {claim.supporting_count} supporting ·{" "}
                            {claim.contradicting_count} contradicting ·{" "}
                            {claim.related_count} related
                          </span>
                          {claim.evidence_ids.map((eid) => (
                            <a
                              key={eid}
                              href={`#evidence-${eid}`}
                              className="inline-flex focus:outline-none"
                            >
                              <Badge
                                variant="info"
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
            )}

            {/* HDBSCAN Event Clusters */}
            {eventClusters.length > 0 && (
              <div className="space-y-2.5">
                <div className="verification-heading flex items-center justify-between gap-2">
                  <h4 className="flex items-center gap-1.5 font-semibold text-ink">
                    <Layers
                      className="h-3.5 w-3.5 text-accent"
                      aria-hidden="true"
                    />
                    Detected event clusters ({eventClusters.length})
                  </h4>
                  <span className="text-[11px] text-ink-muted">
                    Grouped by wording and meaning using HDBSCAN and BERT
                  </span>
                </div>
                <EventClusterGraph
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
                        id={`event-cluster-${cluster.cluster_id}`}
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
                              {cluster.source_count === 1
                                ? "source"
                                : "sources"}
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
                            <span>
                              Sources: {cluster.publishers.join(", ")}
                            </span>
                          )}
                          {cluster.passage_ids.map((eid) => (
                            <a
                              key={eid}
                              href={`#evidence-${eid}`}
                              className="inline-flex focus:outline-none"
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
            )}

            {/* BM25 Ranked Evidence Passages */}
            {passages.length > 0 && (
              <div className="space-y-2.5">
                <div className="verification-heading flex items-center justify-between gap-2">
                  <h4 className="font-semibold text-ink">
                    Ranked evidence passages ({passages.length})
                  </h4>
                  <span className="text-[11px] text-ink-muted">
                    Ordered by relevance to the claim
                  </span>
                </div>
                <ul className="space-y-2.5">
                  {passages.map((passage) => {
                    const safeUrl = toSafeHttpUrl(passage.url);
                    const stanceCfg =
                      STANCE_CONFIG[passage.stance] ?? STANCE_CONFIG.related;
                    const sameEvent = passage.event_cluster
                      ? passages.find(
                          (other) =>
                            other.event_cluster === passage.event_cluster,
                        )
                      : undefined;
                    return (
                      <li
                        key={passage.id}
                        id={`evidence-${passage.id}`}
                        className="scroll-mt-20 rounded-lg border border-border-subtle bg-elevated/40 p-3"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="verification-source min-w-0 flex-1 space-y-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <Badge variant="outline" className="tabular-nums">
                                [{passage.id}]
                              </Badge>
                              <Badge variant="neutral">
                                {SOURCE_TYPE_LABELS[passage.source_type]}
                                {passage.provider !==
                                  SOURCE_TYPE_LABELS[passage.source_type] &&
                                  ` · ${passage.provider}`}
                              </Badge>
                              {passage.rating && (
                                <Badge variant="warning">
                                  Rated: {passage.rating}
                                </Badge>
                              )}
                            </div>
                            {safeUrl ? (
                              <a
                                href={safeUrl}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 font-semibold text-accent hover:text-accent-hover hover:underline"
                              >
                                <span>{passage.title}</span>
                                <ExternalLink
                                  className="h-3 w-3 shrink-0"
                                  aria-hidden="true"
                                />
                              </a>
                            ) : (
                              <p className="font-semibold text-ink">
                                {passage.title}
                              </p>
                            )}
                          </div>
                          <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                            {passage.event_cluster && (
                              <a
                                href={`#event-cluster-${passage.event_cluster}`}
                                className="inline-flex focus:outline-none"
                              >
                                <Badge
                                  variant="info"
                                  className="tabular-nums hover:underline"
                                >
                                  Event #{passage.event_cluster}
                                </Badge>
                              </a>
                            )}
                            <Badge variant="outline" className="tabular-nums">
                              Match{" "}
                              {formatScorePercent(passage.relevance_score)}
                            </Badge>
                            {passage.semantic_score != null && (
                              <Badge variant="neutral" className="tabular-nums">
                                BERT{" "}
                                {formatScorePercent(passage.semantic_score)}
                              </Badge>
                            )}
                            <Badge variant={stanceCfg.variant}>
                              {stanceCfg.label}
                            </Badge>
                          </div>
                        </div>
                        {passage.snippet?.trim() &&
                          passage.snippet.trim() !== passage.title?.trim() && (
                            <p className="mt-1.5 leading-relaxed text-ink-secondary">
                              {passage.snippet}
                            </p>
                          )}
                        <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-ink-muted">
                          {passage.publisher && (
                            <span>Source: {passage.publisher}</span>
                          )}
                          {passage.published_at && (
                            <span className="font-mono tabular-nums">
                              {formatTimestamp(passage.published_at)}
                            </span>
                          )}
                          {sameEvent && sameEvent.id !== passage.id && (
                            <a
                              href={`#evidence-${sameEvent.id}`}
                              className="hover:underline"
                            >
                              Same event as [{sameEvent.id}]
                            </a>
                          )}
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}

            {/* Source Breakdown: kept directly visible when no ranked passages exist,
                or tucked cleanly into an expandable disclosure once passages are rendered */}
            <details
              open={passages.length === 0}
              className="rounded-lg border border-border-subtle p-3"
            >
              <summary className="cursor-pointer select-none font-semibold text-ink">
                Verification sources &amp; provider coverage
              </summary>
              <div className="mt-3 space-y-4">
                {knowledge && (
                  <div className="space-y-2 rounded-lg border border-border-subtle p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <p className="flex items-center gap-1.5 font-semibold text-ink">
                          <BookOpen
                            className="h-3.5 w-3.5 text-ink-muted"
                            aria-hidden="true"
                          />
                          Wikipedia Reference Knowledge
                        </p>
                        {knowledge.status_reason && (
                          <p className="text-ink-muted">
                            {knowledge.status_reason}
                          </p>
                        )}
                      </div>
                      <SourceStatusBadge status={knowledge.status} />
                    </div>
                    {knowledge.articles.length > 0 && (
                      <ul className="space-y-2 pt-1">
                        {knowledge.articles.map((art, idx) => {
                          const safeUrl = toSafeHttpUrl(art.url);
                          return (
                            <li
                              key={`${art.url}-${idx}`}
                              className="rounded-md border border-border-subtle bg-elevated/40 p-2.5"
                            >
                              {safeUrl ? (
                                <a
                                  href={safeUrl}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1 font-medium text-accent hover:text-accent-hover hover:underline"
                                >
                                  <span>{art.title}</span>
                                  <ExternalLink
                                    className="h-3 w-3 shrink-0"
                                    aria-hidden="true"
                                  />
                                </a>
                              ) : (
                                <span className="font-medium text-ink">
                                  {art.title}
                                </span>
                              )}
                              <p className="mt-1 line-clamp-2 text-ink-secondary">
                                {art.extract}
                              </p>
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </div>
                )}

                {/* Google Fact Check API */}
                <div className="space-y-2 rounded-lg border border-border-subtle p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="font-semibold text-ink">
                        Google Fact Check API
                      </p>
                      {verification.fact_check.status_reason && (
                        <p className="text-ink-muted">
                          {verification.fact_check.status_reason}
                        </p>
                      )}
                    </div>
                    <SourceStatusBadge
                      status={verification.fact_check.status}
                    />
                  </div>

                  {verification.fact_check.matches.length > 0 && (
                    <ul className="space-y-2 pt-1">
                      {verification.fact_check.matches.map((match, idx) => {
                        const safeUrl = toSafeHttpUrl(match.review_url);
                        return (
                          <li
                            key={`${match.claim_text.slice(0, 32)}-${idx}`}
                            className="rounded-md border border-border-subtle bg-elevated/40 p-2.5"
                          >
                            <div className="flex flex-wrap items-start justify-between gap-2">
                              <p className="font-medium text-ink">
                                &ldquo;{match.claim_text}&rdquo;
                              </p>
                              {match.textual_rating && (
                                <Badge variant="warning">
                                  {match.textual_rating}
                                </Badge>
                              )}
                            </div>
                            <div className="mt-1.5 flex flex-wrap items-center gap-3 text-[11px] text-ink-muted">
                              {match.publisher_name && (
                                <span>Publisher: {match.publisher_name}</span>
                              )}
                              {match.claimant && (
                                <span>Claimant: {match.claimant}</span>
                              )}
                              {match.review_date && (
                                <span className="font-mono tabular-nums">
                                  {formatTimestamp(match.review_date)}
                                </span>
                              )}
                              {safeUrl && (
                                <a
                                  href={safeUrl}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1 font-medium text-accent hover:text-accent-hover hover:underline"
                                >
                                  {match.title || "Read fact-check"}
                                  <ExternalLink
                                    className="h-3 w-3"
                                    aria-hidden="true"
                                  />
                                </a>
                              )}
                            </div>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>

                {/* ClaimBuster */}
                <div className="space-y-2 rounded-lg border border-border-subtle p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="font-semibold text-ink">
                        ClaimBuster check-worthiness
                      </p>
                      {verification.claimbuster.status_reason && (
                        <p className="text-ink-muted">
                          {verification.claimbuster.status_reason}
                        </p>
                      )}
                    </div>
                    <SourceStatusBadge
                      status={verification.claimbuster.status}
                    />
                  </div>

                  {verification.claimbuster.max_score !== null && (
                    <div className="flex flex-wrap gap-4 font-mono text-[11px] tabular-nums text-ink-secondary">
                      <span>
                        Peak score:{" "}
                        <strong className="font-semibold text-ink">
                          {formatScorePercent(
                            verification.claimbuster.max_score,
                          )}
                        </strong>
                      </span>
                      {verification.claimbuster.mean_score !== null && (
                        <span>
                          Mean score:{" "}
                          <strong className="font-semibold text-ink">
                            {formatScorePercent(
                              verification.claimbuster.mean_score,
                            )}
                          </strong>
                        </span>
                      )}
                    </div>
                  )}

                  {verification.claimbuster.top_claims.length > 0 && (
                    <ul className="space-y-1.5 pt-1">
                      {verification.claimbuster.top_claims.map((claim, idx) => (
                        <li
                          key={`${claim.sentence.slice(0, 24)}-${idx}`}
                          className="flex flex-wrap items-start justify-between gap-2 rounded-md border border-border-subtle px-2.5 py-2"
                        >
                          <span className="flex-1 text-ink-secondary">
                            {claim.sentence}
                          </span>
                          <Badge
                            variant="info"
                            className="shrink-0 tabular-nums"
                          >
                            {formatScorePercent(claim.score)}
                          </Badge>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                {/* News cross-check */}
                <div className="space-y-2 rounded-lg border border-border-subtle p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="flex items-center gap-1.5 font-semibold text-ink">
                        <Newspaper
                          className="h-3.5 w-3.5 text-ink-muted"
                          aria-hidden="true"
                        />
                        {formatNewsProviderName(
                          verification.news_coverage.provider,
                        )}
                      </p>
                      {verification.news_coverage.status_reason && (
                        <p className="text-ink-muted">
                          {verification.news_coverage.status_reason}
                          {verification.news_coverage.query
                            ? ` · Query: "${verification.news_coverage.query}"`
                            : ""}
                        </p>
                      )}
                    </div>
                    <SourceStatusBadge
                      status={verification.news_coverage.status}
                    />
                  </div>

                  {verification.news_coverage.articles.length > 0 && (
                    <ul className="space-y-2 pt-1">
                      {verification.news_coverage.articles.map(
                        (article, idx) => {
                          const safeUrl = toSafeHttpUrl(article.url);
                          const stanceCfg = STANCE_CONFIG[article.stance_hint];
                          return (
                            <li
                              key={`${article.url}-${idx}`}
                              className="rounded-md border border-border-subtle bg-elevated/40 p-2.5"
                            >
                              <div className="flex flex-wrap items-start justify-between gap-2">
                                <div className="min-w-0 flex-1">
                                  {safeUrl ? (
                                    <a
                                      href={safeUrl}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="inline-flex items-center gap-1 font-medium text-accent hover:text-accent-hover hover:underline"
                                    >
                                      <span>{article.title}</span>
                                      <ExternalLink
                                        className="h-3 w-3 shrink-0"
                                        aria-hidden="true"
                                      />
                                    </a>
                                  ) : (
                                    <span className="font-medium text-ink">
                                      {article.title}
                                    </span>
                                  )}
                                  {article.description && (
                                    <p className="mt-1 line-clamp-2 text-ink-secondary">
                                      {article.description}
                                    </p>
                                  )}
                                </div>
                                <Badge variant={stanceCfg.variant}>
                                  {stanceCfg.label}
                                </Badge>
                              </div>
                              <div className="mt-1.5 flex flex-wrap gap-3 text-[11px] text-ink-muted">
                                {article.source_name && (
                                  <span>Source: {article.source_name}</span>
                                )}
                                {article.published_at && (
                                  <span className="font-mono tabular-nums">
                                    {formatTimestamp(article.published_at)}
                                  </span>
                                )}
                              </div>
                            </li>
                          );
                        },
                      )}
                    </ul>
                  )}
                </div>
              </div>
            </details>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
