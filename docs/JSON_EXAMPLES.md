# Canonical JSON Contract Examples (`v1.0.0`)

Every JSON block below is validated automatically in CI against the Pydantic v2 schemas in `shared/contracts/` (`tests/contract/test_docs_and_ts_parity.py`).

---

## 1. Text-Only `AnalysisRequest`

<!-- schema: AnalysisRequest -->
```json
{
  "schema_version": "1.0.0",
  "input_type": "text",
  "text": "Officials in Geneva confirmed on Tuesday that emergency energy reserves remain above seasonal targets despite rumors circulating online.",
  "media": null,
  "source_context": "User pasted news paragraph",
  "skip_cache": false
}
```

---

## 2. Meme Image `AnalysisRequest`

<!-- schema: AnalysisRequest -->
```json
{
  "schema_version": "1.0.0",
  "input_type": "meme",
  "text": "Breaking protests erupt in Springfield tonight!",
  "media": {
    "filename": "springfield_meme.jpg",
    "mime_type": "image/jpeg",
    "size_bytes": 482310,
    "duration_seconds": null,
    "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
  },
  "source_context": "Uploaded meme image with caption",
  "skip_cache": false
}
```

---

## 3. Text-Only Completed `AnalysisResponse`

<!-- schema: AnalysisResponse -->
```json
{
  "schema_version": "1.0.0",
  "analysis_id": "2c8d4f88-5c11-4f91-9b34-8d2e1b67a901",
  "input_type": "text",
  "status": "completed",
  "results": {
    "nlp": {
      "schema_version": "1.0.0",
      "status": "success",
      "status_reason": null,
      "confidence": 0.86,
      "confidence_level": "high",
      "model_meta": {
        "model_id": "deberta-v3-small-credibility",
        "model_version": "1.0.0",
        "runtime": "onnx",
        "weights_sha256": null,
        "calibrated": true,
        "is_baseline": false,
        "latency_ms": 142
      },
      "sub_models": [
        {
          "model_id": "roberta-base-bias",
          "model_version": "1.0.0",
          "runtime": "onnx",
          "weights_sha256": null,
          "calibrated": true,
          "is_baseline": false,
          "latency_ms": 118
        }
      ],
      "warnings": [],
      "error": null,
      "processing_ms": 274,
      "alphabetic_token_count": 20,
      "credibility": {
        "risk_score": 0.22,
        "risk_tier": "low",
        "confidence": 0.86
      },
      "bias": {
        "slant": "center",
        "probabilities": {
          "left": 0.14,
          "center": 0.72,
          "right": 0.14
        },
        "loaded_language_score": 0.18,
        "confidence": 0.82
      },
      "sensationalism_score": 0.15,
      "evidence_spans": [
        {
          "text": "Officials in Geneva confirmed on Tuesday that emergency energy reserves remain above seasonal targets",
          "start_char": 0,
          "end_char": 101,
          "impact_score": 0.21,
          "signal_type": "misinformation_risk",
          "source": "user_text"
        }
      ]
    },
    "vision": null,
    "ocr": null,
    "geolocation": {
      "schema_version": "1.0.0",
      "status": "success",
      "status_reason": null,
      "confidence": 0.94,
      "confidence_level": "high",
      "model_meta": {
        "model_id": "spacy-en-core-web-lg",
        "model_version": "3.8.0",
        "runtime": "spacy",
        "weights_sha256": null,
        "calibrated": false,
        "is_baseline": true,
        "latency_ms": 48
      },
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 62,
      "locations": [
        {
          "surface_form": "Geneva",
          "resolved_name": "Geneva, Switzerland",
          "entity_type": "GPE",
          "provenance": "user_text",
          "latitude": 46.2044,
          "longitude": 6.1432,
          "country_code": "CH",
          "admin_level": "canton_capital",
          "provider": "geonamescache",
          "confidence": 0.94,
          "context_snippet": "Officials in Geneva confirmed on Tuesday",
          "ambiguity_note": null
        }
      ],
      "unresolved_mentions": [],
      "exif_gps_present": false,
      "coordinate_conflict_detected": false,
      "conflict_summary": null
    }
  },
  "final_result": {
    "schema_version": "1.0.0",
    "status": "success",
    "status_reason": null,
    "confidence": 0.86,
    "confidence_level": "high",
    "model_meta": {
      "model_id": "rule-weighted-fusion",
      "model_version": "1.0.0",
      "runtime": "deterministic",
      "weights_sha256": null,
      "calibrated": false,
      "is_baseline": false,
      "latency_ms": 3
    },
    "sub_models": [],
    "warnings": [],
    "error": null,
    "processing_ms": 4,
    "overall_risk_score": 0.22,
    "risk_tier": "low",
    "summary": "Linguistic indicators suggest low misinformation risk and neutral reporting style; visual modalities were not applicable for a text-only submission.",
    "disclaimer": "Outputs represent probabilistic linguistic and forensic indicators and do not constitute definitive real-world fact verification.",
    "cross_modal": {
      "status": "missing_results",
      "similarity_score": null,
      "confidence": null,
      "mismatch_suspected": null,
      "summary": "Cross-modal check skipped for text-only input.",
      "model_meta": null
    },
    "contributions": [
      {
        "modality": "nlp",
        "module_status": "success",
        "included_in_score": true,
        "raw_risk_score": 0.22,
        "base_weight": 0.45,
        "normalized_weight": 1.0,
        "rationale": "Only predictive text modality evaluated."
      },
      {
        "modality": "vision",
        "module_status": "missing_results",
        "included_in_score": false,
        "raw_risk_score": null,
        "base_weight": 0.35,
        "normalized_weight": 0.0,
        "rationale": "Skipped for text-only submission."
      }
    ],
    "evaluated_modalities": ["nlp", "geolocation"],
    "unavailable_modalities": ["vision", "ocr", "cross_modal"],
    "key_findings": [
      "Low linguistic misinformation risk (0.22) with high model confidence (0.86).",
      "1 geographic mention resolved from user_text: Geneva, Switzerland."
    ]
  },
  "created_at": "2026-11-27T10:15:00Z",
  "completed_at": "2026-11-27T10:15:01Z",
  "processing_ms": 395,
  "cached": false,
  "content_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
  "error": null
}
```

---

## 4. Multimodal Meme Completed `AnalysisResponse` (with No-Face `missing_results` & `low_confidence` Geo)

<!-- schema: AnalysisResponse -->
```json
{
  "schema_version": "1.0.0",
  "analysis_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "input_type": "meme",
  "status": "completed",
  "results": {
    "nlp": {
      "schema_version": "1.0.0",
      "status": "success",
      "status_reason": null,
      "confidence": 0.84,
      "confidence_level": "high",
      "model_meta": {
        "model_id": "deberta-v3-small-credibility",
        "model_version": "1.0.0",
        "runtime": "onnx",
        "weights_sha256": null,
        "calibrated": true,
        "is_baseline": false,
        "latency_ms": 155
      },
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 210,
      "alphabetic_token_count": 22,
      "credibility": {
        "risk_score": 0.68,
        "risk_tier": "moderate",
        "confidence": 0.84
      },
      "bias": {
        "slant": "right",
        "probabilities": {
          "left": 0.12,
          "center": 0.25,
          "right": 0.63
        },
        "loaded_language_score": 0.74,
        "confidence": 0.78
      },
      "sensationalism_score": 0.81,
      "evidence_spans": [
        {
          "text": "CURFEW DECLARED ACROSS DOWNTOWN SPRINGFIELD TONIGHT",
          "start_char": 0,
          "end_char": 51,
          "impact_score": 0.79,
          "signal_type": "sensationalism",
          "source": "ocr_text"
        }
      ]
    },
    "vision": {
      "schema_version": "1.0.0",
      "status": "success",
      "status_reason": null,
      "confidence": 0.81,
      "confidence_level": "high",
      "model_meta": {
        "model_id": "convnext-tiny-tamper",
        "model_version": "1.0.0",
        "runtime": "onnx",
        "weights_sha256": null,
        "calibrated": true,
        "is_baseline": false,
        "latency_ms": 188
      },
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 340,
      "sampled_frame_count": 1,
      "visual_risk_score": 0.24,
      "ela": {
        "status": "success",
        "artifact_url": "/media/ela/f47ac10b-58cc-4372-a567-0e02b2c3d479.png",
        "anomaly_score": 0.19,
        "quality_factor": 90,
        "summary": "Uniform JPEG recompression residuals across background."
      },
      "exif": {
        "status": "success",
        "exif_present": false,
        "camera_make": null,
        "camera_model": null,
        "software_tag": null,
        "captured_at": null,
        "gps": null,
        "anomaly_notes": ["EXIF metadata stripped (common in social media exports)."]
      },
      "manipulation": {
        "status": "success",
        "manipulation_score": 0.24,
        "risk_tier": "low",
        "confidence": 0.81,
        "is_synthetic_suspected": false
      },
      "deepfake": {
        "status": "missing_results",
        "faces_detected": 0,
        "frames_evaluated": 1,
        "deepfake_score": null,
        "risk_tier": null,
        "confidence": null,
        "aggregation_method": null,
        "flagged_frames": []
      },
      "flagged_frames": []
    },
    "ocr": {
      "schema_version": "1.0.0",
      "status": "success",
      "status_reason": null,
      "confidence": 0.91,
      "confidence_level": "high",
      "model_meta": {
        "model_id": "easyocr-en",
        "model_version": "1.7.2",
        "runtime": "easyocr",
        "weights_sha256": null,
        "calibrated": false,
        "is_baseline": true,
        "latency_ms": 420
      },
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 435,
      "raw_text": "10:42 PM BREAKING: CURFEW DECLARED ACROSS DOWNTOWN SPRINGFIELD TONIGHT",
      "cleaned_text": "BREAKING: CURFEW DECLARED ACROSS DOWNTOWN SPRINGFIELD TONIGHT",
      "alphabetic_token_count": 8,
      "regions": [
        {
          "text": "BREAKING: CURFEW DECLARED ACROSS DOWNTOWN SPRINGFIELD TONIGHT",
          "confidence": 0.91,
          "bbox": {
            "x_min": 24.0,
            "y_min": 40.0,
            "x_max": 612.0,
            "y_max": 118.0
          },
          "frame_index": 0,
          "timestamp_seconds": 0.0,
          "filtered_as_ui_chrome": false
        }
      ],
      "frames_sampled": 1,
      "deduplicated_line_count": 0,
      "ui_chrome_stripped_count": 1
    },
    "geolocation": {
      "schema_version": "1.0.0",
      "status": "low_confidence",
      "status_reason": "Toponym 'Springfield' matches multiple US states without disambiguating admin context.",
      "confidence": 0.44,
      "confidence_level": "low",
      "model_meta": {
        "model_id": "spacy-en-core-web-lg",
        "model_version": "3.8.0",
        "runtime": "spacy",
        "weights_sha256": null,
        "calibrated": false,
        "is_baseline": true,
        "latency_ms": 51
      },
      "sub_models": [],
      "warnings": ["Ambiguous toponym resolved using population prior."],
      "error": null,
      "processing_ms": 84,
      "locations": [
        {
          "surface_form": "Springfield",
          "resolved_name": "Springfield, Illinois, United States",
          "entity_type": "GPE",
          "provenance": "ocr_text",
          "latitude": 39.7817,
          "longitude": -89.6501,
          "country_code": "US",
          "admin_level": "state_capital",
          "provider": "geonamescache",
          "confidence": 0.44,
          "context_snippet": "CURFEW DECLARED ACROSS DOWNTOWN SPRINGFIELD",
          "ambiguity_note": "Multiple US cities named Springfield; defaulted to highest population match."
        }
      ],
      "unresolved_mentions": [],
      "exif_gps_present": false,
      "coordinate_conflict_detected": false,
      "conflict_summary": null
    }
  },
  "final_result": {
    "schema_version": "1.0.0",
    "status": "success",
    "status_reason": null,
    "confidence": 0.79,
    "confidence_level": "medium",
    "model_meta": {
      "model_id": "rule-weighted-fusion",
      "model_version": "1.0.0",
      "runtime": "deterministic",
      "weights_sha256": null,
      "calibrated": false,
      "is_baseline": false,
      "latency_ms": 5
    },
    "sub_models": [],
    "warnings": [],
    "error": null,
    "processing_ms": 38,
    "overall_risk_score": 0.54,
    "risk_tier": "moderate",
    "summary": "Elevated linguistic sensationalism and weak image-text alignment detected, while visual tampering indicators remain low.",
    "disclaimer": "Outputs represent probabilistic linguistic and forensic indicators and do not constitute definitive real-world fact verification.",
    "cross_modal": {
      "status": "success",
      "similarity_score": 0.25,
      "confidence": 0.77,
      "mismatch_suspected": true,
      "summary": "Low semantic alignment between image scene and protest curfew claim.",
      "model_meta": {
        "model_id": "clip-vit-base-patch32",
        "model_version": "1.0.0",
        "runtime": "onnx",
        "weights_sha256": null,
        "calibrated": false,
        "is_baseline": true,
        "latency_ms": 31
      }
    },
    "contributions": [
      {
        "modality": "nlp",
        "module_status": "success",
        "included_in_score": true,
        "raw_risk_score": 0.68,
        "base_weight": 0.45,
        "normalized_weight": 0.45,
        "rationale": "Linguistic credibility risk and sensationalism."
      },
      {
        "modality": "vision",
        "module_status": "success",
        "included_in_score": true,
        "raw_risk_score": 0.24,
        "base_weight": 0.35,
        "normalized_weight": 0.35,
        "rationale": "Whole-image tampering check; no faces detected for deepfake."
      },
      {
        "modality": "cross_modal",
        "module_status": "success",
        "included_in_score": true,
        "raw_risk_score": 0.75,
        "base_weight": 0.2,
        "normalized_weight": 0.2,
        "rationale": "1 - CLIP similarity (0.25) indicates potential out-of-context caption."
      },
      {
        "modality": "ocr",
        "module_status": "success",
        "included_in_score": false,
        "raw_risk_score": null,
        "base_weight": 0.0,
        "normalized_weight": 0.0,
        "rationale": "Upstream text extractor feeding NLP and Geolocation."
      }
    ],
    "evaluated_modalities": ["nlp", "vision", "ocr", "geolocation", "cross_modal"],
    "unavailable_modalities": [],
    "key_findings": [
      "Moderate linguistic risk (0.68) with high sensationalism (0.81).",
      "Potential out-of-context image-text mismatch (CLIP similarity 0.25).",
      "No human faces detected; deepfake sub-check marked missing_results."
    ]
  },
  "created_at": "2026-11-27T10:20:00Z",
  "completed_at": "2026-11-27T10:20:02Z",
  "processing_ms": 1120,
  "cached": false,
  "content_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "error": null
}
```

---

## 5. Partial `AnalysisResponse` (`unavailable_model` & `insufficient_input` Non-Penalized)

<!-- schema: AnalysisResponse -->
```json
{
  "schema_version": "1.0.0",
  "analysis_id": "7a9f2210-12ab-4d30-8811-443322110099",
  "input_type": "image",
  "status": "partial",
  "results": {
    "nlp": {
      "schema_version": "1.0.0",
      "status": "success",
      "status_reason": null,
      "confidence": 0.78,
      "confidence_level": "medium",
      "model_meta": {
        "model_id": "deberta-v3-small-credibility",
        "model_version": "1.0.0",
        "runtime": "onnx",
        "weights_sha256": null,
        "calibrated": true,
        "is_baseline": false,
        "latency_ms": 134
      },
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 150,
      "alphabetic_token_count": 21,
      "credibility": {
        "risk_score": 0.31,
        "risk_tier": "low",
        "confidence": 0.78
      },
      "bias": null,
      "sensationalism_score": 0.2,
      "evidence_spans": []
    },
    "vision": {
      "schema_version": "1.0.0",
      "status": "unavailable_model",
      "status_reason": "Vision manipulation weights are not loaded in registry.yaml.",
      "confidence": null,
      "confidence_level": null,
      "model_meta": null,
      "sub_models": [],
      "warnings": ["Vision forensics skipped because checkpoint is unavailable."],
      "error": null,
      "processing_ms": 2,
      "sampled_frame_count": 1,
      "visual_risk_score": null,
      "ela": null,
      "exif": null,
      "manipulation": null,
      "deepfake": null
    },
    "ocr": {
      "schema_version": "1.0.0",
      "status": "insufficient_input",
      "status_reason": "Only 2 alphabetic tokens detected in image.",
      "confidence": null,
      "confidence_level": null,
      "model_meta": null,
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 195,
      "raw_text": "STOP",
      "cleaned_text": "STOP",
      "alphabetic_token_count": 1,
      "regions": [],
      "frames_sampled": 1,
      "deduplicated_line_count": 0,
      "ui_chrome_stripped_count": 0
    },
    "geolocation": {
      "schema_version": "1.0.0",
      "status": "missing_results",
      "status_reason": "No geographical entities or EXIF GPS coordinates found.",
      "confidence": null,
      "confidence_level": null,
      "model_meta": null,
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 38,
      "locations": [],
      "unresolved_mentions": [],
      "exif_gps_present": false,
      "coordinate_conflict_detected": false,
      "conflict_summary": null
    }
  },
  "final_result": {
    "schema_version": "1.0.0",
    "status": "success",
    "status_reason": "Completed using NLP only; unavailable vision model excluded without score penalty.",
    "confidence": 0.78,
    "confidence_level": "medium",
    "model_meta": {
      "model_id": "rule-weighted-fusion",
      "model_version": "1.0.0",
      "runtime": "deterministic",
      "weights_sha256": null,
      "calibrated": false,
      "is_baseline": false,
      "latency_ms": 2
    },
    "sub_models": [],
    "warnings": ["Vision forensics unavailable; weight renormalized over active modalities."],
    "error": null,
    "processing_ms": 3,
    "overall_risk_score": 0.31,
    "risk_tier": "low",
    "summary": "Partial report completed from user text alone because vision model weights were unavailable.",
    "disclaimer": "Outputs represent probabilistic linguistic and forensic indicators and do not constitute definitive real-world fact verification.",
    "cross_modal": {
      "status": "unavailable_model",
      "similarity_score": null,
      "confidence": null,
      "mismatch_suspected": null,
      "summary": "CLIP checkpoint unavailable.",
      "model_meta": null
    },
    "contributions": [
      {
        "modality": "nlp",
        "module_status": "success",
        "included_in_score": true,
        "raw_risk_score": 0.31,
        "base_weight": 0.45,
        "normalized_weight": 1.0,
        "rationale": "Renormalized to 1.0 after excluding unavailable vision and cross-modal modules."
      },
      {
        "modality": "vision",
        "module_status": "unavailable_model",
        "included_in_score": false,
        "raw_risk_score": null,
        "base_weight": 0.35,
        "normalized_weight": 0.0,
        "rationale": "Excluded without penalty because vision model is unavailable."
      },
      {
        "modality": "cross_modal",
        "module_status": "unavailable_model",
        "included_in_score": false,
        "raw_risk_score": null,
        "base_weight": 0.2,
        "normalized_weight": 0.0,
        "rationale": "Excluded without penalty because CLIP model is unavailable."
      }
    ],
    "evaluated_modalities": ["nlp"],
    "unavailable_modalities": ["vision", "ocr", "geolocation", "cross_modal"],
    "key_findings": [
      "NLP risk score 0.31 computed cleanly without penalty from unavailable vision module."
    ]
  },
  "created_at": "2026-11-27T10:25:00Z",
  "completed_at": "2026-11-27T10:25:01Z",
  "processing_ms": 400,
  "cached": false,
  "content_sha256": null,
  "error": null
}
```

---

## 6. All-Unavailable / Inconclusive `AnalysisResponse`

<!-- schema: AnalysisResponse -->
```json
{
  "schema_version": "1.0.0",
  "analysis_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "input_type": "image",
  "status": "partial",
  "results": {
    "nlp": {
      "schema_version": "1.0.0",
      "status": "insufficient_input",
      "status_reason": "Combined user and OCR text contains 0 alphabetic tokens (< 15 minimum).",
      "confidence": null,
      "confidence_level": null,
      "model_meta": null,
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 1,
      "alphabetic_token_count": 0,
      "credibility": null,
      "bias": null,
      "sensationalism_score": null,
      "evidence_spans": []
    },
    "vision": {
      "schema_version": "1.0.0",
      "status": "unavailable_model",
      "status_reason": "Vision model not loaded.",
      "confidence": null,
      "confidence_level": null,
      "model_meta": null,
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 1,
      "sampled_frame_count": 1,
      "visual_risk_score": null,
      "ela": null,
      "exif": null,
      "manipulation": null,
      "deepfake": null
    },
    "ocr": {
      "schema_version": "1.0.0",
      "status": "missing_results",
      "status_reason": "No text regions detected in image.",
      "confidence": null,
      "confidence_level": null,
      "model_meta": null,
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 110,
      "raw_text": "",
      "cleaned_text": "",
      "alphabetic_token_count": 0,
      "regions": [],
      "frames_sampled": 1,
      "deduplicated_line_count": 0,
      "ui_chrome_stripped_count": 0
    },
    "geolocation": {
      "schema_version": "1.0.0",
      "status": "missing_results",
      "status_reason": "No spatial mentions or EXIF GPS tags present.",
      "confidence": null,
      "confidence_level": null,
      "model_meta": null,
      "sub_models": [],
      "warnings": [],
      "error": null,
      "processing_ms": 5,
      "locations": [],
      "unresolved_mentions": [],
      "exif_gps_present": false,
      "coordinate_conflict_detected": false,
      "conflict_summary": null
    }
  },
  "final_result": {
    "schema_version": "1.0.0",
    "status": "unavailable_model",
    "status_reason": "Zero predictive modalities produced a score.",
    "confidence": null,
    "confidence_level": null,
    "model_meta": null,
    "sub_models": [],
    "warnings": ["All predictive modules unavailable or lacking sufficient input."],
    "error": null,
    "processing_ms": 1,
    "overall_risk_score": null,
    "risk_tier": "inconclusive",
    "summary": "Inconclusive: no predictive AI modules could evaluate this submission.",
    "disclaimer": "Outputs represent probabilistic linguistic and forensic indicators and do not constitute definitive real-world fact verification.",
    "cross_modal": null,
    "contributions": [
      {
        "modality": "nlp",
        "module_status": "insufficient_input",
        "included_in_score": false,
        "raw_risk_score": null,
        "base_weight": 0.45,
        "normalized_weight": 0.0,
        "rationale": "Fewer than 15 alphabetic tokens."
      },
      {
        "modality": "vision",
        "module_status": "unavailable_model",
        "included_in_score": false,
        "raw_risk_score": null,
        "base_weight": 0.35,
        "normalized_weight": 0.0,
        "rationale": "Vision model not loaded."
      }
    ],
    "evaluated_modalities": [],
    "unavailable_modalities": ["nlp", "vision", "ocr", "geolocation", "cross_modal"],
    "key_findings": ["No numeric verdict generated because no predictive signals were available."]
  },
  "created_at": "2026-11-27T10:30:00Z",
  "completed_at": "2026-11-27T10:30:01Z",
  "processing_ms": 120,
  "cached": false,
  "content_sha256": null,
  "error": null
}
```

---

## 7. In-Flight `ProcessingStatus`

<!-- schema: ProcessingStatus -->
```json
{
  "schema_version": "1.0.0",
  "analysis_id": "3c5e1a70-891b-4c22-910a-5566778899aa",
  "input_type": "video",
  "status": "processing",
  "stage": "processing_nlp_geo",
  "progress_percent": 65,
  "module_statuses": {
    "nlp": "processing",
    "vision": "success",
    "ocr": "success",
    "geolocation": "processing",
    "fusion": "processing"
  },
  "message": "Running linguistic credibility and geoparsing on deduplicated video keyframe OCR.",
  "poll_after_ms": 1500,
  "created_at": "2026-11-27T10:35:00Z",
  "updated_at": "2026-11-27T10:35:08Z",
  "error": null
}
```

---

## 8. Paginated `AnalysisHistory`

<!-- schema: AnalysisHistory -->
```json
{
  "schema_version": "1.0.0",
  "items": [
    {
      "analysis_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
      "input_type": "meme",
      "status": "completed",
      "risk_tier": "moderate",
      "overall_risk_score": 0.54,
      "confidence": 0.79,
      "title_or_snippet": "Breaking protests erupt in Springfield tonight!",
      "location_count": 1,
      "created_at": "2026-11-27T10:20:00Z",
      "completed_at": "2026-11-27T10:20:02Z"
    },
    {
      "analysis_id": "2c8d4f88-5c11-4f91-9b34-8d2e1b67a901",
      "input_type": "text",
      "status": "completed",
      "risk_tier": "low",
      "overall_risk_score": 0.22,
      "confidence": 0.86,
      "title_or_snippet": "Officials in Geneva confirmed on Tuesday that emergency energy reserves remain above seasonal targets...",
      "location_count": 1,
      "created_at": "2026-11-27T10:15:00Z",
      "completed_at": "2026-11-27T10:15:01Z"
    }
  ],
  "total": 3,
  "page": 1,
  "page_size": 2,
  "total_pages": 2,
  "has_next": true
}
```

---

## 9. Validation `ErrorResponse` (`422`)

<!-- schema: ErrorResponse -->
```json
{
  "schema_version": "1.0.0",
  "error": {
    "code": "TEXT_TOO_SHORT",
    "message": "Submitted text must contain at least 50 non-whitespace characters.",
    "retryable": false,
    "details": {
      "min_chars": 50,
      "actual_chars": 18
    }
  },
  "issues": [
    {
      "field": "text",
      "message": "text must contain at least 50 non-whitespace characters",
      "code": "TEXT_TOO_SHORT"
    }
  ],
  "request_id": "req_01JDR8Z9W2K8",
  "analysis_id": null,
  "timestamp": "2026-11-27T10:40:00Z"
}
```

---

## 10. Unavailable Model `ErrorResponse` (`503`)

<!-- schema: ErrorResponse -->
```json
{
  "schema_version": "1.0.0",
  "error": {
    "code": "MODEL_UNAVAILABLE",
    "message": "Configured ONNX model artifact is not loaded on this worker.",
    "retryable": true,
    "details": {
      "model_id": "convnext-tiny-tamper"
    }
  },
  "issues": [],
  "request_id": "req_01JDR91A4M7Q",
  "analysis_id": "7a9f2210-12ab-4d30-8811-443322110099",
  "timestamp": "2026-11-27T10:41:00Z"
}
```
