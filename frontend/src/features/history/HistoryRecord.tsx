import {
  ArrowUpRight,
  FileText,
  Film,
  Image as ImageIcon,
  Link2,
  MapPin,
  Trash2,
} from "lucide-react";
import { Link } from "react-router-dom";
import type { AnalysisHistoryItem } from "../../types";
import {
  deriveHistoryAssessmentLabel,
  formatRiskTierLabel,
  formatScorePercent,
  formatTimestamp,
} from "../../utils";

const icons = {
  text: FileText,
  url: Link2,
  video: Film,
  meme: ImageIcon,
  screenshot: ImageIcon,
  image: ImageIcon,
};

export function HistoryRecord({
  item,
  onDelete,
  disabled,
}: {
  item: AnalysisHistoryItem;
  onDelete: () => void;
  disabled: boolean;
}) {
  const id = encodeURIComponent(item.analysis_id);
  const report = "/results/" + id;
  const Icon = icons[item.input_type];
  const score = item.overall_risk_score;
  const assessment = deriveHistoryAssessmentLabel(item.risk_tier, item.status);
  return (
    <li className="hp-record">
      <div className="hp-title">
        <span className="hp-icon">
          <Icon size={20} />
        </span>
        <div>
          <small>
            <b>{item.input_type}</b>
            <span>{item.status}</span>
          </small>
          <h3>
            <Link to={report}>{item.title_or_snippet || "Untitled"}</Link>
          </h3>
          <time dateTime={item.created_at}>
            {formatTimestamp(item.created_at)}
          </time>
        </div>
      </div>
      <div className="hp-assessment">
        <span data-tier={item.status === "failed" ? "failed" : item.risk_tier}>
          {assessment}
        </span>
        <small>Confidence {formatScorePercent(item.confidence)}</small>
      </div>
      <div className="hp-scores">
        <strong>
          Credibility{" "}
          <span>
            {score === null ? "Unavailable" : formatScorePercent(1 - score)}
          </span>
        </strong>
        <small>
          {formatRiskTierLabel(item.risk_tier)}
          {score !== null && " · " + formatScorePercent(score)}
        </small>
        {score !== null && (
          <meter
            min={0}
            max={1}
            value={score}
            aria-label="Risk score"
            data-tier={item.risk_tier}
          />
        )}
      </div>
      <div className="hp-controls">
        {item.location_count > 0 && (
          <Link
            to={"/map?analysisId=" + id}
            aria-label="Map"
            title="View locations on map"
          >
            <MapPin size={15} /> Map ({item.location_count})
          </Link>
        )}
        <Link to={report}>
          View report
          <ArrowUpRight size={15} />
        </Link>
        <button
          disabled={disabled}
          aria-label={"Delete analysis " + item.analysis_id}
          title="Delete analysis"
          onClick={onDelete}
        >
          <Trash2 size={16} />
        </button>
      </div>
    </li>
  );
}
