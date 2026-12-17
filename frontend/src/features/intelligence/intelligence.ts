export interface Feed {
  id: string;
  name: string;
  enabled: boolean;
  last_success_at: string | null;
  last_error: string | null;
}

export interface Incident {
  id: string;
  title: string;
  state: "open" | "investigating" | "resolved" | "dismissed";
  updated_at: string;
}

export interface Watch {
  id: string;
  name: string;
  keywords: string;
  priority: string;
  enabled: boolean;
}

export interface Alert {
  id: string;
  rule_id: string;
  event_id: string;
  priority: string;
  matched_terms: string;
  last_matched_at: string;
  acknowledged_at: string | null;
}

export interface Investigation {
  event: Incident;
  report_count: number;
  revision_count: number;
  reports: {
    id: string;
    url: string;
    title: string;
    summary: string;
    source_name: string;
    published_at: string | null;
    first_seen_at: string;
  }[];
  timeline: {
    id: string;
    action: string;
    title: string;
    summary: string;
    recorded_at: string;
  }[];
}

export interface Snapshot {
  sources: Feed[];
  events: Incident[];
  watches: Watch[];
  alerts: Alert[];
}

export const eventStates = [
  "open",
  "investigating",
  "resolved",
  "dismissed",
] as const;

export function safeSourceLink(raw: string): string | undefined {
  try {
    const url = new URL(raw);
    if (
      ["http:", "https:"].includes(url.protocol) &&
      !url.username &&
      !url.password
    )
      return url.href;
  } catch {
    return undefined;
  }
}
