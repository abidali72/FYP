import { ChevronDown, ShieldCheck, SlidersHorizontal } from "lucide-react";
import type { FormEventHandler, ReactNode } from "react";

export function AnalysisComposer({
  children,
  onSubmit,
}: {
  children: ReactNode;
  onSubmit: FormEventHandler<HTMLFormElement>;
}) {
  return (
    <div className="aw-composer">
      <form className="aw-form space-y-5" onSubmit={onSubmit}>
        {children}
      </form>
      <details className="aw-privacy">
        <summary>
          <ShieldCheck size={16} aria-hidden="true" />
          Use public material only.
          <span>
            How data is used <ChevronDown size={14} />
          </span>
        </summary>
        <p>
          Reports can store submitted text, extracted text and location data.
          When live lookups are enabled, external providers can receive text
          excerpts and place names. Analyzing a URL contacts the publisher. You
          can delete saved reports from History.
        </p>
      </details>
    </div>
  );
}

export function AnalysisOptions({ children }: { children: ReactNode }) {
  return (
    <details className="group/options rounded-lg border border-border-subtle bg-canvas/50">
      <summary className="flex min-h-11 cursor-pointer list-none items-center justify-between gap-2 rounded-lg px-3 text-xs font-medium text-ink-secondary hover:text-ink [&::-webkit-details-marker]:hidden">
        <span className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4" aria-hidden="true" />
          Options
        </span>
        <ChevronDown
          className="h-4 w-4 transition-transform group-open/options:rotate-180"
          aria-hidden="true"
        />
      </summary>
      <div className="space-y-4 px-3 pb-4 pt-1">{children}</div>
    </details>
  );
}
