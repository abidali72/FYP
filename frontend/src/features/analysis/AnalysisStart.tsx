import { ArrowRight, ClipboardPenLine, Link2, Search, X } from "lucide-react";
import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

export function AnalysisStart({
  variant,
}: {
  variant: "landing" | "workspace";
}) {
  const landing = variant === "landing";
  const [draft, setDraft] = useState("");
  const field = useRef<HTMLTextAreaElement>(null);
  const navigate = useNavigate();
  const value = draft.trim();
  const isUrl = /^(https?:\/\/|www\.)\S+$/i.test(value);
  const mode = isUrl ? "url" : "text";
  const DraftIcon = isUrl ? Link2 : landing ? Search : ClipboardPenLine;
  return (
    <form
      className={landing ? "sq-start" : "ws-start"}
      onSubmit={(event) => {
        event.preventDefault();
        if (!value) {
          if (landing) navigate("/analyze");
          return;
        }
        const content =
          isUrl && /^www\./i.test(value) ? "https://" + value : value;
        navigate("/analyze?mode=" + mode, {
          state: { workspaceDraft: { mode, content } },
        });
      }}
    >
      <DraftIcon size={20} aria-hidden="true" />
      <textarea
        ref={field}
        dir="auto"
        aria-label="Claim, article or URL"
        placeholder={
          landing ? "Paste a claim or URL…" : "Paste a claim, article or URL"
        }
        rows={1}
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (
            event.key === "Enter" &&
            !event.shiftKey &&
            !event.nativeEvent.isComposing
          ) {
            event.preventDefault();
            event.currentTarget.form?.requestSubmit();
          }
        }}
      />
      {value && (
        <button
          type="button"
          aria-label="Clear draft"
          onClick={() => {
            setDraft("");
            field.current?.focus();
          }}
        >
          <X size={16} />
        </button>
      )}
      <button
        className={landing ? "sq-go" : "ws-go"}
        type="submit"
        disabled={!landing && !value}
        aria-label={
          landing && !value
            ? "Start analyzing"
            : isUrl
              ? "Continue to URL analysis"
              : "Continue to text analysis"
        }
      >
        <span>{landing && !value ? "Start analyzing" : "Continue"}</span>{" "}
        <ArrowRight size={17} />
      </button>
    </form>
  );
}
