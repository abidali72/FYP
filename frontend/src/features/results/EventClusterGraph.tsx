import { GitBranch, RotateCcw } from "lucide-react";
import { useMemo, useState } from "react";
import { Badge, type BadgeVariant } from "../../components/ui";
import type {
  ClaimVerificationItem,
  EventClusterStance,
  EventClusterSummary,
  EvidencePassage,
  NewsStanceHint,
} from "../../types";
import { formatScorePercent } from "../../utils";

const STANCE_STROKE: Record<EventClusterStance | NewsStanceHint, string> = {
  corroborating: "#10b981",
  contradicting: "#f43f5e",
  contested: "#f59e0b",
  related: "#0ea5e9",
};

const CLUSTER_BADGE: Record<
  EventClusterStance,
  { label: string; variant: BadgeVariant }
> = {
  corroborating: { label: "Corroborating", variant: "success" },
  contradicting: { label: "Contradicting", variant: "danger" },
  contested: { label: "Contested", variant: "warning" },
  related: { label: "Related event", variant: "info" },
};

export function EventClusterGraph({
  suffix = "",
  claims,
  clusters,
  passages,
  claimText,
}: {
  claims: ClaimVerificationItem[];
  suffix?: string;
  clusters: EventClusterSummary[];
  passages: EvidencePassage[];
  claimText?: string;
}) {
  const [activeClusterId, setActiveClusterId] = useState<number | null>(null);

  const visibleClaims = useMemo(() => {
    if (claims.length > 0) {
      return claims.slice(0, 3).map((item, idx) => ({
        index: idx,
        label: item.claim_text,
        status: item.status,
      }));
    }
    return [
      {
        index: 0,
        label: claimText || "Submitted claim or question",
        status: "unverified" as const,
      },
    ];
  }, [claims, claimText]);

  const passageById = useMemo(() => {
    const map = new Map<string, EvidencePassage>();
    for (const p of passages) {
      map.set(p.id, p);
    }
    return map;
  }, [passages]);

  const activeCluster =
    activeClusterId !== null
      ? (clusters.find((c) => c.cluster_id === activeClusterId) ?? null)
      : null;

  const displayedPassages = useMemo(() => {
    const clustered = passages.filter((p) => p.event_cluster !== null);
    const pool = clustered.length > 0 ? clustered : passages;
    if (!activeCluster) {
      return pool.slice(0, 8);
    }
    const memberSet = new Set(activeCluster.passage_ids);
    return pool.filter((p) => memberSet.has(p.id)).slice(0, 8);
  }, [activeCluster, passages]);

  if (clusters.length === 0) {
    return null;
  }

  return (
    <section
      aria-label="Event cluster relationship graph"
      className="rounded-lg border border-border-subtle bg-elevated/35 p-3.5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <GitBranch className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
          <span className="font-semibold text-ink">
            Event clustering &amp; source graph
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[11px] text-ink-muted">
          <span className="inline-flex items-center gap-1">
            <span
              className="inline-block h-2 w-2 rounded-full bg-emerald-500"
              aria-hidden="true"
            />
            Support
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              className="inline-block h-2 w-2 rounded-full bg-rose-500"
              aria-hidden="true"
            />
            Refute
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              className="inline-block h-2 w-2 rounded-full bg-amber-500"
              aria-hidden="true"
            />
            Contested
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              className="inline-block h-2 w-2 rounded-full bg-sky-500"
              aria-hidden="true"
            />
            Related
          </span>
          {activeClusterId !== null && (
            <button
              type="button"
              onClick={() => setActiveClusterId(null)}
              className="inline-flex items-center gap-1 rounded border border-border-subtle px-1.5 py-0.5 text-[11px] font-medium text-ink hover:bg-canvas"
            >
              <RotateCcw className="h-3 w-3" aria-hidden="true" />
              Show all
            </button>
          )}
        </div>
      </div>

      {/* Topological SVG link summary connecting claims -> HDBSCAN clusters -> publishers */}
      <div className="mb-3 hidden overflow-hidden rounded-md border border-border-subtle/70 bg-canvas/60 px-2 py-1.5 md:block">
        <svg
          viewBox="0 0 600 96"
          className="h-20 w-full"
          role="img"
          aria-label={`Graph showing ${visibleClaims.length} claim node(s), ${clusters.length} HDBSCAN event cluster(s), and ${displayedPassages.length} source citation(s)`}
        >
          {clusters.slice(0, 4).map((cluster, cIdx) => {
            const cCount = Math.min(clusters.length, 4);
            const cy = ((cIdx + 1) / (cCount + 1)) * 96;
            const focused =
              activeClusterId === null ||
              activeClusterId === cluster.cluster_id;
            const stroke =
              STANCE_STROKE[cluster.stance] ?? STANCE_STROKE.related;
            return (
              <g key={cluster.cluster_id} opacity={focused ? 0.92 : 0.22}>
                {visibleClaims.map((claimNode, qIdx) => {
                  const qy = ((qIdx + 1) / (visibleClaims.length + 1)) * 96;
                  return (
                    <path
                      key={`q-${claimNode.index}-c-${cluster.cluster_id}`}
                      d={`M 48 ${qy} C 165 ${qy}, 185 ${cy}, 290 ${cy}`}
                      fill="none"
                      stroke={stroke}
                      strokeWidth={focused ? 2 : 1.25}
                      strokeDasharray={
                        cluster.stance === "contested" ? "4 3" : undefined
                      }
                    />
                  );
                })}
                {cluster.passage_ids.slice(0, 6).map((pid, pOffset) => {
                  const pIdx = displayedPassages.findIndex((p) => p.id === pid);
                  if (pIdx < 0) return null;
                  const py =
                    ((pIdx + 1) / (Math.max(1, displayedPassages.length) + 1)) *
                    96;
                  const p = passageById.get(pid);
                  const pStroke = p
                    ? (STANCE_STROKE[p.stance] ?? stroke)
                    : stroke;
                  return (
                    <path
                      key={`c-${cluster.cluster_id}-p-${pid}-${pOffset}`}
                      d={`M 310 ${cy} C 415 ${cy}, 440 ${py}, 552 ${py}`}
                      fill="none"
                      stroke={pStroke}
                      strokeWidth={focused ? 1.8 : 1.1}
                    />
                  );
                })}
                <circle
                  cx={300}
                  cy={cy}
                  r={7}
                  fill={stroke}
                  stroke="currentColor"
                  strokeOpacity={0.25}
                />
              </g>
            );
          })}
          {visibleClaims.map((claimNode, qIdx) => {
            const qy = ((qIdx + 1) / (visibleClaims.length + 1)) * 96;
            return (
              <circle
                key={`node-q-${claimNode.index}`}
                cx={42}
                cy={qy}
                r={5.5}
                fill="#64748b"
              />
            );
          })}
          {displayedPassages.map((passage, pIdx) => {
            const py =
              ((pIdx + 1) / (Math.max(1, displayedPassages.length) + 1)) * 96;
            const pStroke =
              STANCE_STROKE[passage.stance] ?? STANCE_STROKE.related;
            return (
              <circle
                key={`node-p-${passage.id}`}
                cx={558}
                cy={py}
                r={5}
                fill={pStroke}
              />
            );
          })}
        </svg>
      </div>

      {/* Interactive 3-tier columns */}
      <div className="grid gap-3 md:grid-cols-3">
        <div className="space-y-1.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
            1. Claims / Inquiry
          </p>
          <ul className="space-y-1.5">
            {visibleClaims.map((node) => (
              <li
                key={node.index}
                className="rounded-md border border-border-subtle bg-canvas px-2.5 py-2 text-[11px] text-ink"
              >
                <p className="line-clamp-2 font-medium">{node.label}</p>
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-1.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
            2. HDBSCAN Event Clusters
          </p>
          <ul className="space-y-1.5">
            {clusters.map((cluster) => {
              const selected = activeClusterId === cluster.cluster_id;
              const dimmed = activeClusterId !== null && !selected;
              const badgeCfg =
                CLUSTER_BADGE[cluster.stance] ?? CLUSTER_BADGE.related;
              const coherencePct =
                cluster.coherence_score != null
                  ? Math.round(cluster.coherence_score * 100)
                  : null;
              return (
                <li key={cluster.cluster_id}>
                  <button
                    type="button"
                    aria-pressed={selected}
                    onClick={() =>
                      setActiveClusterId(selected ? null : cluster.cluster_id)
                    }
                    className={`w-full rounded-md border px-2.5 py-2 text-left transition ${
                      selected
                        ? "border-accent bg-accent/10"
                        : "border-border-subtle bg-canvas hover:border-accent/50"
                    } ${dimmed ? "opacity-55" : ""}`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1">
                      <span className="font-semibold text-ink">
                        Event #{cluster.cluster_id}
                      </span>
                      <Badge variant={badgeCfg.variant}>{badgeCfg.label}</Badge>
                    </div>
                    <p className="mt-1 line-clamp-1 text-[11px] text-ink-secondary">
                      {cluster.label}
                    </p>
                    {coherencePct !== null && (
                      <div className="mt-1.5 space-y-1">
                        <div className="flex justify-between text-[10px] text-ink-muted">
                          <span>BERT coherence</span>
                          <span className="font-mono tabular-nums">
                            {formatScorePercent(cluster.coherence_score!)}
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-border-subtle">
                          <div
                            className="h-full rounded-full bg-accent"
                            style={{
                              width: `${Math.max(6, Math.min(100, coherencePct))}%`,
                            }}
                          />
                        </div>
                      </div>
                    )}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>

        <div className="space-y-1.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
            3. Publisher Passages
          </p>
          <ul className="space-y-1.5">
            {displayedPassages.map((passage) => {
              const stanceBorder =
                passage.stance === "corroborating"
                  ? "border-emerald-500/40"
                  : passage.stance === "contradicting"
                    ? "border-rose-500/40"
                    : "border-border-subtle";
              return (
                <li key={passage.id}>
                  <a
                    href={`#evidence-${passage.id}${suffix}`}
                    className={`flex items-center justify-between gap-2 rounded-md border bg-canvas px-2.5 py-2 text-[11px] hover:border-accent ${stanceBorder}`}
                  >
                    <div className="min-w-0">
                      <span className="font-mono font-semibold text-accent">
                        [{passage.id}]
                      </span>{" "}
                      <span className="truncate font-medium text-ink">
                        {passage.publisher || passage.provider}
                      </span>
                    </div>
                    <span className="shrink-0 font-mono text-[10px] tabular-nums text-ink-muted">
                      {formatScorePercent(passage.relevance_score)}
                    </span>
                  </a>
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </section>
  );
}
