import {
  Activity,
  BarChart3,
  Clock,
  FileText,
  Globe,
  Info,
  LayoutDashboard,
  Users,
  type LucideIcon,
} from "lucide-react";

export interface NavItemConfig {
  to: string;
  label: string;
  end?: boolean;
  icon: LucideIcon;
  title: string;
  subtitle: string;
}

export const PRIMARY_NAV_ITEMS: readonly NavItemConfig[] = [
  {
    to: "/workspace",
    label: "Overview",
    end: true,
    icon: LayoutDashboard,
    title: "Overview",
    subtitle: "Counts and system status",
  },
  {
    to: "/intelligence",
    label: "Event intelligence",
    icon: Activity,
    title: "Event intelligence",
    subtitle: "Source reports and event timelines",
  },
  {
    to: "/analyze",
    label: "Analysis",
    icon: FileText,
    title: "Analysis",
    subtitle: "Check a claim, webpage, image, or video",
  },
  {
    to: "/results",
    label: "Results",
    icon: BarChart3,
    title: "Analysis results",
    subtitle: "Scores and module outputs",
  },
  {
    to: "/map",
    label: "Geography",
    icon: Globe,
    title: "Geographical dashboard",
    subtitle: "Places mentioned in analyzed content",
  },
  {
    to: "/history",
    label: "History",
    icon: Clock,
    title: "History",
    subtitle: "Past analyses",
  },
  {
    to: "/account",
    label: "Account",
    icon: Users,
    title: "Account and workspace",
    subtitle: "Session and workspace access",
  },
  {
    to: "/about",
    label: "About",
    icon: Info,
    title: "About project",
    subtitle: "How it works and its limits",
  },
];

export function getRouteMetadata(pathname: string): {
  title: string;
  subtitle: string;
} {
  const matched = PRIMARY_NAV_ITEMS.find((item) =>
    item.end ? pathname === item.to : pathname.startsWith(item.to),
  );
  if (matched) {
    return {
      title: matched.title,
      subtitle: matched.subtitle,
    };
  }
  return {
    title: "Not found",
    subtitle: "",
  };
}
