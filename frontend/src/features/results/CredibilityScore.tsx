import { formatScorePercent } from "../../utils";

export function CredibilityScore({ value }: { value: number | null }) {
  return (
    <div className="rp-score">
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle cx="60" cy="60" r="54" />
        {value !== null && value > 0 && (
          <circle
            cx="60"
            cy="60"
            r="54"
            pathLength="100"
            strokeDasharray={`${value * 100} 100`}
            transform="rotate(-90 60 60)"
          />
        )}
      </svg>
      <span>Credibility score</span>
      {value === null ? (
        <b>Unavailable</b>
      ) : (
        <strong>{formatScorePercent(value)}</strong>
      )}
    </div>
  );
}
