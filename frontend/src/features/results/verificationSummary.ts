import {
  BookOpen,
  CircleHelp,
  Scale,
  ShieldAlert,
  ShieldCheck,
  ShieldX,
  ShieldQuestion,
} from "lucide-react";
import type { EvidenceVerdict, EvidenceVerificationResult } from "../../types";
import { isQuestionText } from "../../utils";

const verdicts = {
  supported: {
    label: "Supported by evidence",
    icon: ShieldCheck,
    tone: "positive",
    reason: "Sources support all the claims checked.",
  },
  partially_supported: {
    label: "Partially supported",
    icon: ShieldAlert,
    tone: "mixed",
    reason: "Sources support some claims. Others remain unverified.",
  },
  contested: {
    label: "Mixed evidence",
    icon: Scale,
    tone: "mixed",
    reason: "The evidence includes both support and contradictions.",
  },
  refuted: {
    label: "Refuted by evidence",
    icon: ShieldX,
    tone: "negative",
    reason: "The sources contradict at least one claim.",
  },
  unverified: {
    label: "Unverified",
    icon: ShieldQuestion,
    tone: "neutral",
    reason: "The available evidence is too limited for a verdict.",
  },
} satisfies Record<
  EvidenceVerdict,
  { label: string; icon: typeof ShieldCheck; tone: string; reason: string }
>;

export function verificationVerdict(
  verification?: EvidenceVerificationResult | null,
  claimText?: string,
) {
  if (!verification || verification.status === "unavailable") {
    return {
      label: verification ? "Verification unavailable" : "No external check",
      icon: CircleHelp,
      tone: "neutral",
      reason: verification
        ? "External sources could not be checked. The claim remains unverified."
        : "This report has no external fact-check result.",
    };
  }
  const claims = verification.claims ?? [];
  const verdict = verification.overall_verdict ?? "unverified";
  const passages = verification.evidence_passages ?? [];
  const summary = verification.grounded_summary?.trim();
  const question =
    claimText || (claims.length === 1 ? claims[0].claim_text : "");
  if (question && isQuestionText(question) && summary && passages.length) {
    // Keep the answer and its citation separate from the retrieval log.
    const answer = summary.split(/ Reviewed \d+ ranked passage/)[0];
    if (
      verdict === "unverified" &&
      answer.startsWith("Direct answer from retrieved sources")
    ) {
      return {
        label: "Reference answer",
        icon: BookOpen,
        tone: "reference",
        reason: answer.replace(
          /^Direct answer from retrieved sources (\(.*?\)): (.+)$/,
          "$2 $1",
        ),
      };
    }
    if (answer.startsWith("Answer:"))
      return { ...verdicts[verdict], reason: answer };
  }
  const config = verdicts[verdict] ?? verdicts.unverified;
  if (verdict === "unverified") {
    if (!passages.length) {
      const hasMatches =
        verification.fact_check.matches.length ||
        verification.news_coverage.articles.length ||
        verification.knowledge_base?.articles.length;
      return {
        ...config,
        reason: hasMatches
          ? "Related results are available, but there is no overall finding."
          : "No matching evidence was found. The claim could still be true or false.",
      };
    }
    if (passages.every((p) => p.stance === "related")) {
      return {
        ...config,
        reason:
          "The sources give background information without confirming or refuting the claim.",
      };
    }
  }
  if (
    claims.length === 1 &&
    (verdict === "supported" || verdict === "refuted")
  ) {
    const stance = verdict === "supported" ? "corroborating" : "contradicting";
    const citation = passages.find(
      (p) => p.stance === stance && claims[0].evidence_ids.includes(p.id),
    );
    if (citation?.publisher) {
      return {
        ...config,
        reason: `Evidence from ${citation.publisher} ${verdict === "supported" ? "supports" : "contradicts"} the claim [${citation.id}].`,
      };
    }
    return {
      ...config,
      reason:
        verdict === "supported"
          ? "The cited evidence supports this claim."
          : "The cited evidence contradicts this claim.",
    };
  }
  return config;
}

export function selectPassages(
  verification?: EvidenceVerificationResult | null,
) {
  const passages = verification?.evidence_passages ?? [];
  const verdict = verification?.overall_verdict;
  const cited = new Set(verification?.claims?.flatMap((c) => c.evidence_ids));
  const ranked = [
    ...passages.filter((p) => cited.has(p.id)),
    ...passages.filter((p) => !cited.has(p.id)),
  ];
  const supporting = ranked.find((p) => p.stance === "corroborating");
  const contradicting = ranked.find((p) => p.stance === "contradicting");
  const priority = [];
  if (
    verdict === "supported" ||
    verdict === "partially_supported" ||
    verdict === "contested"
  )
    priority.push(supporting);
  if (verdict === "refuted" || verdict === "contested")
    priority.push(contradicting);
  if (verdict === "unverified")
    priority.push(
      passages.find((p) => p.id === verification?.claims?.[0]?.evidence_ids[0]),
    );
  const highlighted = [...new Set([...priority, ...ranked])]
    .filter((p) => p !== undefined)
    .slice(0, 2);
  return {
    highlighted,
    remaining: passages.filter((p) => !highlighted.includes(p)),
  };
}
