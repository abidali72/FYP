import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import globe from "../assets/map-globe.webp";
import { GeographicalDashboardFeature } from "../features/map/GeographicalDashboardFeature";
import "./GeographicalDashboardPage.css";

export function GeographicalDashboardPage() {
  return (
    <div className="gm">
      <header className="aw-intro">
        <div>
          <p className="aw-kicker">Geography</p>
          <h1>
            Location <em>map.</em>
          </h1>
          <p className="aw-lede">
            Explore places mentioned in text, detected in images or recorded by
            photo GPS.
          </p>
          <Link to="/analyze" className="gm-primary">
            New analysis <ArrowRight size={17} />
          </Link>
        </div>
        <img src={globe} width="900" height="486" alt="" />
      </header>
      <GeographicalDashboardFeature />
    </div>
  );
}
