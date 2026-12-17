import {
  ArrowUpRight,
  BookOpen,
  ChartNoAxesColumn,
  Eye,
  Files,
  FileText,
  Gauge,
  LayoutDashboard,
} from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { RiskSpectrumBar } from "../../components/ui";
import { CredibilityScore } from "./CredibilityScore";

const views = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Evidence", icon: Files },
  { name: "Scoring", icon: ChartNoAxesColumn },
] as const;

export function SampleReport() {
  const [view, setView] = useState<(typeof views)[number]["name"]>("Overview");
  return (
    <section aria-label="Sample report" className="rp-sample">
      <div className="rp-sample-header">
        <div role="group" aria-label="Explore sample report">
          {views.map(({ name, icon: Icon }) => (
            <button
              key={name}
              aria-pressed={view === name}
              aria-controls="sample-content"
              onClick={() => setView(name)}
            >
              <Icon size={18} />
              {name}
            </button>
          ))}
        </div>
        <span>
          <Eye size={15} /> Sample report
        </span>
      </div>
      <div id="sample-content" aria-live="polite">
        {view === "Overview" && (
          <div className="rp-overview">
            <CredibilityScore value={0.58} />
            <div>
              <span className="rp-verdict">Needs verification</span>
              <h2>“All city buses will be electric by June.”</h2>
              <p>
                The city plans to introduce electric buses on two routes in
                June. Neither source confirms a switch across the entire fleet.
              </p>
            </div>
          </div>
        )}
        {view === "Evidence" && (
          <div className="rp-sources">
            <article>
              <span className="aw-kicker">Source 01</span>
              <h2>Transit office bulletin</h2>
              <p>
                Ten electric buses will start service on the university and
                station routes in June. The office gives no date for replacing
                the rest of the fleet.
              </p>
            </article>
            <article>
              <span className="aw-kicker">Source 02</span>
              <h2>Metro Journal</h2>
              <p>
                The paper describes the new buses as a pilot. The city will
                review operating costs before it decides whether to expand the
                program.
              </p>
            </article>
          </div>
        )}
        {view === "Scoring" && (
          <div className="rp-scoring">
            <div>
              <h2>How to read the score</h2>
              <p>
                The example uses a combined risk score of 42%. Subtracting that
                from 100% gives a credibility score of 58%. Read the sources to
                check what the claim gets right.
              </p>
            </div>
            <RiskSpectrumBar
              score={0.42}
              riskTier="moderate"
              label="Combined risk score"
            />
          </div>
        )}
      </div>
      <dl className="rp-stats">
        <div>
          <FileText />
          <dt>Input type</dt>
          <dd>Text claim</dd>
        </div>
        <div>
          <BookOpen />
          <dt>Sources reviewed</dt>
          <dd>2 sources</dd>
        </div>
        <div>
          <Gauge />
          <dt>Model confidence</dt>
          <dd>76%</dd>
        </div>
      </dl>
      <footer>
        <span>This example uses a fictional claim, sources and scores.</span>
        <Link to="/about">
          How it works <ArrowUpRight size={15} />
        </Link>
      </footer>
    </section>
  );
}
