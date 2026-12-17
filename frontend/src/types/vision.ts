import type { ModuleResultBase } from "./common";
import type { ModuleStatus, RiskTier } from "./enums";

export interface GPSCoordinates {
  latitude: number;
  longitude: number;
  altitude_meters: number | null;
}

export interface ELAArtifact {
  status: ModuleStatus;
  artifact_url: string | null;
  anomaly_score: number | null;
  quality_factor: number;
  summary: string | null;
}

export interface EXIFForensics {
  status: ModuleStatus;
  exif_present: boolean;
  camera_make: string | null;
  camera_model: string | null;
  software_tag: string | null;
  captured_at: string | null;
  gps: GPSCoordinates | null;
  anomaly_notes: string[];
}

export interface ManipulationPrediction {
  status: ModuleStatus;
  manipulation_score: number | null;
  risk_tier: Exclude<RiskTier, "inconclusive"> | null;
  confidence: number | null;
  is_synthetic_suspected: boolean | null;
}

export interface FlaggedVideoFrame {
  frame_index: number;
  timestamp_seconds: number;
  deepfake_score: number;
  thumbnail_url: string | null;
}

export type DeepfakeAggregationMethod =
  "single_image" | "max_pool" | "top_k_mean";

export interface DeepfakePrediction {
  status: ModuleStatus;
  faces_detected: number;
  frames_evaluated: number;
  deepfake_score: number | null;
  risk_tier: Exclude<RiskTier, "inconclusive"> | null;
  confidence: number | null;
  aggregation_method: DeepfakeAggregationMethod | null;
  flagged_frames: FlaggedVideoFrame[];
}

export interface VisionResult extends ModuleResultBase {
  sampled_frame_count: number;
  visual_risk_score: number | null;
  ela: ELAArtifact | null;
  exif: EXIFForensics | null;
  manipulation: ManipulationPrediction | null;
  deepfake: DeepfakePrediction | null;
  flagged_frames?: FlaggedVideoFrame[];
}
