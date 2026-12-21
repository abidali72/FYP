import { fireEvent, render, screen, within } from "@testing-library/react";
import { VerificationEvidenceSection } from "../src/features/results/VerificationEvidenceSection";
import type {
  ClaimVerificationStatus,
  EvidencePassage,
  EvidenceVerificationResult,
} from "../src/types";

function report(
  statuses: ClaimVerificationStatus[],
): EvidenceVerificationResult {
  const source = { status: "available" as const, status_reason: null };
  return {
    schema_version: "1",
    status: "completed",
    status_reason: null,
    processing_ms: 100,
    fact_check: { ...source, queries_searched: [], matches: [] },
    claimbuster: {
      ...source,
      max_score: null,
      mean_score: null,
      top_claims: [],
    },
    news_coverage: { ...source, query: null, total_results: 0, articles: [] },
    claims: statuses.map((status, i) => ({
      claim_text: `Statement ${i + 1}`,
      status,
      check_worthiness: 0.92,
      supporting_count: status === "supported" ? 1 : 0,
      contradicting_count: status === "refuted" ? 1 : 0,
      related_count: 0,
      evidence_ids: [`E${i + 1}`],
      rationale: `Explanation ${i + 1}`,
    })),
    evidence_passages: statuses.map((status, i): EvidencePassage => ({
      id: `E${i + 1}`,
      title: `Article ${i + 1}`,
      snippet: `Excerpt ${i + 1}`,
      provider: "News",
      publisher: "Reporter",
      source_type: "news",
      published_at: null,
      rating: null,
      relevance_score: 0.8,
      matched_claim_index: i,
      url: i === 0 ? "javascript:alert(1)" : `https://example.org/${i}`,
      stance:
        status === "supported"
          ? "corroborating"
          : status === "refuted"
            ? "contradicting"
            : "related",
    })),
  };
}

describe("Verification overview", () => {
  it("opens citations inside the correct input tab when two reports share IDs", () => {
    const data = report(["supported", "supported", "supported"]);
    render(
      <>
        <VerificationEvidenceSection verification={data} />
        <VerificationEvidenceSection verification={data} />
      </>,
    );
    const links = screen.getAllByRole("link", { name: "Evidence E3" });
    expect(links[0].getAttribute("href")).not.toEqual(
      links[1].getAttribute("href"),
    );
    fireEvent.click(links[1]);
    const articles = screen.getAllByText("Article 3");
    expect(articles[0]).not.toBeVisible();
    expect(articles[1]).toBeVisible();
  });
  it("shows claim percentages and both sides of a mixed report before the long lists", () => {
    const data = report(["supported", "supported", "refuted", "unverified"]);
    data.overall_verdict = "contested";
    render(<VerificationEvidenceSection verification={data} />);
    expect(
      screen.getByRole("heading", { name: "Mixed evidence" }),
    ).toBeVisible();
    expect(screen.getByText("4 claims checked")).toBeVisible();
    expect(screen.getByText("50%")).toBeVisible();
    expect(screen.getAllByText("25%")).toHaveLength(2);
    expect(screen.getByText("Article 1")).toBeVisible();
    expect(screen.queryByRole("link", { name: "Article 1" })).toBeNull();
    expect(screen.getByText("Article 3")).toBeVisible();
    expect(screen.getByText("Article 4")).not.toBeVisible();
    expect(screen.getByText("Statement 4")).not.toBeVisible();
    fireEvent.click(screen.getByText("Claims (4)"));
    expect(screen.getByText("Statement 4")).toBeVisible();
    fireEvent.click(screen.getByRole("link", { name: "Evidence E4" }));
    expect(screen.getByText("Article 4")).toBeVisible();
    expect(screen.getByText("Explanation 4")).not.toBeVisible();
    fireEvent.click(screen.getAllByText("Why this result?")[3]);
    expect(screen.getByText("Explanation 4")).toBeVisible();
  });
  it("keeps unsupported portions visible without inventing a truth score", () => {
    const data = report(["supported", "unverified", "unverified"]);
    data.overall_verdict = "partially_supported";
    data.evidence_confidence = 0.99;
    render(<VerificationEvidenceSection verification={data} />);
    expect(
      screen.getByRole("heading", { name: "Partially supported" }),
    ).toBeVisible();
    expect(screen.getByText("33%")).toBeVisible();
    expect(screen.getByText("67%")).toBeVisible();
    expect(screen.queryByText(/99%|99.0%|Model risk/)).not.toBeInTheDocument();
  });
  it("keeps a related passage separate from a decisive verdict or a reference answer", () => {
    const data = report(["unverified"]);
    data.claims![0].related_count = 1;
    data.overall_verdict = "unverified";
    data.grounded_summary = "Retrieved material did not establish a verdict.";
    render(
      <VerificationEvidenceSection
        claimText="Is that true?"
        verification={data}
      />,
    );
    expect(screen.getByRole("heading", { name: "Unverified" })).toBeVisible();
    expect(screen.getByText("Context only")).toBeVisible();
    expect(screen.queryByText("Reference answer")).not.toBeInTheDocument();
    expect(screen.queryByText("100%")).not.toBeInTheDocument();
  });
  it("distinguishes missing, unavailable and empty checks", () => {
    const data = report([]);
    const { rerender } = render(<VerificationEvidenceSection />);
    const panel = within(
      screen.getByRole("region", { name: "Verification results" }),
    );
    expect(panel.getByText("No external check")).toBeVisible();
    rerender(
      <VerificationEvidenceSection
        verification={{
          ...data,
          status: "unavailable",
          overall_verdict: "supported",
        }}
      />,
    );
    expect(panel.getByText("Verification unavailable")).toBeVisible();
    expect(panel.queryByText("Supported by evidence")).toBeNull();
    rerender(<VerificationEvidenceSection verification={data} />);
    expect(panel.getByText("Unverified")).toBeVisible();
    expect(panel.getByText(/No matching evidence/)).toBeVisible();
  });
});
