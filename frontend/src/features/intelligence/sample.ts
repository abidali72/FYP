import type { Incident, Investigation, Snapshot } from "./intelligence";

// Fictional, read-only examples. Never send these IDs to workspace endpoints.
const publishers = [
  "City Desk",
  "Metro Journal",
  "Energy Bulletin",
  "Civic Review",
];
function story(
  id: string,
  title: string,
  state: Incident["state"],
  articles: [number, string, string, string][],
): Investigation {
  const reports = articles.map(
    ([publisher, time, headline, summary], index) => ({
      id: id + "-" + index,
      title: headline,
      summary,
      url: "",
      source_name: publishers[publisher],
      first_seen_at: time,
      published_at: time,
    }),
  );
  return {
    event: { id, title, state, updated_at: reports[0].first_seen_at },
    reports,
    report_count: reports.length,
    revision_count: reports.length,
    timeline: reports.map((report) => ({
      id: report.id,
      title: report.title,
      action: "reported",
      recorded_at: report.first_seen_at,
      summary: report.source_name,
    })),
  };
}

export const sampleStories = [
  story("solar", "Solar power reaches 12 public schools", "investigating", [
    [
      0,
      "2026-05-14T09:30:00Z",
      "Twelve schools switch to rooftop solar",
      "The district says all twelve sites now generate electricity. Two schools are still waiting for backup batteries.",
    ],
    [
      2,
      "2026-05-14T08:15:00Z",
      "District completes the first phase of its solar project",
      "Installers connected the last four rooftops this week. The next phase will add battery storage.",
    ],
    [
      3,
      "2026-05-13T11:00:00Z",
      "School board reviews energy costs",
      "The board requested monthly figures on electricity use before extending the project to other schools.",
    ],
  ]),
  story("transit", "City adds electric buses to two routes", "open", [
    [
      1,
      "2026-05-14T06:20:00Z",
      "New buses begin morning service",
      "The first ten electric buses now serve the station and university routes.",
    ],
    [
      0,
      "2026-05-13T15:30:00Z",
      "Transit office publishes new timetable",
      "The revised timetable includes more frequent weekday service on both routes.",
    ],
  ]),
  story("archive", "Public library opens a digital archive", "resolved", [
    [
      3,
      "2026-05-13T09:45:00Z",
      "Local history collection goes online",
      "The library opened access to digitized newspapers and city maps after a six-month pilot.",
    ],
    [
      0,
      "2026-05-12T07:30:00Z",
      "Library announces archive launch",
      "The collection includes more than a century of local newspapers.",
    ],
  ]),
  story("bridge", "River crossing reopens after repairs", "resolved", [
    [
      1,
      "2026-05-12T06:45:00Z",
      "Pedestrians return to the river bridge",
      "Inspectors cleared the bridge for pedestrians and cyclists after crews replaced damaged railings.",
    ],
  ]),
];

export const sampleSnapshot: Snapshot = {
  events: sampleStories.map(({ event }) => event),
  sources: publishers.map((name, index) => ({
    name,
    id: String(index),
    enabled: true,
    last_success_at: "2026-05-14T09:30:00Z",
    last_error: null,
  })),
  watches: [
    {
      id: "clean",
      name: "School energy projects",
      keywords: "schools solar",
      priority: "high",
      enabled: true,
    },
    {
      id: "bus",
      name: "Public transport",
      keywords: "electric buses",
      priority: "normal",
      enabled: true,
    },
  ],
  alerts: [
    {
      id: "a",
      rule_id: "clean",
      event_id: "solar",
      priority: "high",
      matched_terms: "schools, solar",
      last_matched_at: "2026-05-14T09:30:00Z",
      acknowledged_at: null,
    },
    {
      id: "b",
      rule_id: "bus",
      event_id: "transit",
      priority: "normal",
      matched_terms: "electric, buses",
      last_matched_at: "2026-05-14T06:20:00Z",
      acknowledged_at: "2026-05-14T08:30:00Z",
    },
  ],
};
