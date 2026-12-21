import { ArrowUpRight } from "lucide-react";
import { useEffect, useId, useRef } from "react";
import { Link } from "react-router-dom";
import type { AnalysisResponse } from "../../types";
import { AnalysisReportView } from "../results/AnalysisReportView";

export function InlineAnalysisReport({
  response,
}: {
  response: AnalysisResponse;
}) {
  const headingId = useId();
  const report = useRef<HTMLElement>(null);

  useEffect(() => {
    // The text editor already positions both its claim and article results.
    if (
      response.input_type !== "text" &&
      !report.current?.closest("[hidden]")
    ) {
      report.current?.scrollIntoView?.({ block: "start" });
    }
  }, [response]);

  return (
    <section
      ref={report}
      aria-labelledby={headingId}
      className="space-y-4 scroll-mt-20"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id={headingId} className="text-sm font-semibold text-ink">
          Analysis results
        </h2>
        <Link
          to={"/results/" + encodeURIComponent(response.analysis_id)}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-accent hover:text-accent-hover hover:underline"
        >
          Open full results report
          <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
        </Link>
      </div>
      <AnalysisReportView key={response.analysis_id} response={response} />
    </section>
  );
}
