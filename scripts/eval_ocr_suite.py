"""Reproducible OCR evaluation across degraded English, Roman Urdu, Urdu, and noise guards."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from PIL import features as pil_features

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ocr.config import OCRConfig  # noqa: E402
from ai.ocr.evaluation.metrics import character_error_rate, word_error_rate  # noqa: E402
from ai.ocr.inference.service import OCRService  # noqa: E402
from shared.contracts.enums import InputType  # noqa: E402


def _load_ttf(
    candidates: tuple[str, ...], size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = Path("C:/Windows/Fonts")
    linux_fonts = (
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/truetype/noto"),
    )
    for name in candidates:
        p = win_fonts / name
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
        for root in linux_fonts:
            lp = root / name
            if lp.is_file():
                return ImageFont.truetype(str(lp), size=size)
    return ImageFont.load_default()


def _render_rtl_via_wpf(
    lines: list[str],
    *,
    width: int,
    height: int,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    font_size: int,
    font_family: str = "Arial",
) -> Image.Image:
    """Render properly shaped, right-to-left Urdu/Arabic lines using Windows DirectWrite."""
    with tempfile.TemporaryDirectory(prefix="urdu_wpf_") as wtmp:
        spec_path = Path(wtmp) / "spec.json"
        png_path = Path(wtmp) / "out.png"
        spec_path.write_text(
            json.dumps(
                {
                    "lines": lines,
                    "width": width,
                    "height": height,
                    "bg": list(bg),
                    "fg": list(fg),
                    "font_size": font_size,
                    "font_family": font_family,
                    "out": str(png_path),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        ps_script = (
            "Add-Type -AssemblyName PresentationCore,PresentationFramework,WindowsBase; "
            f"$s = Get-Content -Raw -Encoding UTF8 -Path '{spec_path}' | ConvertFrom-Json; "
            "$bg = [System.Windows.Media.SolidColorBrush]::new("
            "[System.Windows.Media.Color]::FromRgb([byte]$s.bg[0],[byte]$s.bg[1],[byte]$s.bg[2])); "
            "$fg = [System.Windows.Media.SolidColorBrush]::new("
            "[System.Windows.Media.Color]::FromRgb([byte]$s.fg[0],[byte]$s.fg[1],[byte]$s.fg[2])); "
            "$dv = [System.Windows.Media.DrawingVisual]::new(); "
            "$dc = $dv.RenderOpen(); "
            "$dc.DrawRectangle($bg, $null, "
            "[System.Windows.Rect]::new(0,0,[double]$s.width,[double]$s.height)); "
            "$tf = [System.Windows.Media.Typeface]::new([string]$s.font_family); "
            "$ci = [System.Globalization.CultureInfo]::GetCultureInfo('ur-PK'); "
            "$y = 32.0; "
            "foreach ($line in $s.lines) { "
            "$ft = [System.Windows.Media.FormattedText]::new([string]$line, $ci, "
            "[System.Windows.FlowDirection]::RightToLeft, $tf, [double]$s.font_size, $fg, 1.0); "
            "$dc.DrawText($ft, [System.Windows.Point]::new([double]$s.width - 36.0, $y)); "
            "$y += [double]$s.font_size * 2.25; "
            "} "
            "$dc.Close(); "
            "$rtb = [System.Windows.Media.Imaging.RenderTargetBitmap]::new("
            "[int]$s.width, [int]$s.height, 96, 96, [System.Windows.Media.PixelFormats]::Pbgra32); "
            "$rtb.Render($dv); "
            "$enc = [System.Windows.Media.Imaging.PngBitmapEncoder]::new(); "
            "$enc.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($rtb)); "
            "$fs = [System.IO.File]::Create([string]$s.out); "
            "$enc.Save($fs); $fs.Close()"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            check=True,
            capture_output=True,
        )
        return Image.open(png_path).convert("RGB")


def _render_case(
    out_path: Path,
    lines: list[str],
    *,
    condition: str,
    font_size: int = 24,
    font_names: tuple[str, ...] = ("arial.ttf", "DejaVuSans.ttf"),
    chrome_lines: tuple[str, ...] = (),
    rtl: bool = False,
) -> InputType:
    font = _load_ttf(font_names, font_size)
    chrome_font = _load_ttf(font_names, max(14, font_size - 8))
    width, height = 960, 260
    input_type = InputType.IMAGE

    if condition == "dark_mode":
        bg, fg = (18, 22, 28), (238, 242, 246)
        input_type = InputType.SCREENSHOT
    elif condition == "blur_lowcon":
        bg, fg = (212, 216, 220), (88, 92, 98)
    elif condition == "meme_outlined":
        bg, fg = (92, 108, 96), (255, 255, 255)
        input_type = InputType.MEME
    elif condition == "ui_chrome":
        bg, fg = (245, 247, 250), (18, 22, 28)
        input_type = InputType.SCREENSHOT
    else:
        bg, fg = (245, 247, 250), (18, 22, 28)

    if rtl and not pil_features.check("raqm") and os.name == "nt":
        im = _render_rtl_via_wpf(
            lines,
            width=width,
            height=height,
            bg=bg,
            fg=fg,
            font_size=font_size,
        )
    else:
        im = Image.new("RGB", (width, height), bg)
        if condition == "meme_outlined":
            rng = np.random.default_rng(7)
            arr = np.asarray(im, dtype=np.int16)
            noise = rng.integers(-18, 19, size=(height, width, 3))
            im = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

        draw = ImageDraw.Draw(im)
        y = 24
        if chrome_lines:
            draw.text((28, 10), chrome_lines[0], fill=(120, 125, 132), font=chrome_font)
            y = 66
        for line in lines:
            draw_kw: dict[str, Any] = {"font": font}
            x = 36
            if rtl:
                draw_kw["direction"] = "rtl"
                bbox = draw.textbbox((0, 0), line, font=font, direction="rtl")
                tw = bbox[2] - bbox[0]
                x = max(36, width - tw - 36)
            if condition == "meme_outlined":
                draw.text(
                    (x, y),
                    line,
                    fill=fg,
                    stroke_width=2,
                    stroke_fill=(12, 12, 12),
                    **draw_kw,
                )
            else:
                draw.text((x, y), line, fill=fg, **draw_kw)
            y += int(font_size * 2.2)
        if len(chrome_lines) > 1:
            draw.text(
                (36, height - 38),
                chrome_lines[1],
                fill=(120, 125, 132),
                font=chrome_font,
            )

    if condition == "blur_lowcon":
        im = im.filter(ImageFilter.GaussianBlur(radius=1.1))
    elif condition == "tilted_3deg":
        im = im.rotate(3.0, resample=Image.Resampling.BICUBIC, fillcolor=bg)

    if condition == "jpeg_qf40":
        im.save(out_path, format="JPEG", quality=40)
    else:
        im.save(out_path, format="PNG")
    return input_type


def eval_existing_ocr_eval(ocr: OCRService) -> dict[str, Any]:
    manifest_path = REPO_ROOT / "datasets" / "benchmarks" / "ocr_eval" / "manifest.json"
    if not manifest_path.is_file():
        return {"skipped": "manifest missing"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cers: list[float] = []
    wers: list[float] = []
    chrome_leaks = 0
    by_cond: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for item in manifest:
        res = ocr.extract(REPO_ROOT / item["image_path"])
        hyp = res.cleaned_text
        ref = item["reference_text"]
        cer = character_error_rate(ref, hyp)
        wer = word_error_rate(ref, hyp)
        cers.append(cer)
        wers.append(wer)
        by_cond[item["condition"]].append((cer, wer))
        for bad in item.get("ui_chrome_lines", []):
            for tok in ("10:42", "9:15", "retweets", "likes", "subscribe"):
                if tok in bad.lower() and tok in hyp.lower():
                    chrome_leaks += 1
                    break
    return {
        "samples": len(manifest),
        "mean_cer": round(sum(cers) / max(1, len(cers)), 4),
        "mean_wer": round(sum(wers) / max(1, len(wers)), 4),
        "chrome_leak_count": chrome_leaks,
        "by_condition": {
            k: {
                "cer": round(sum(x[0] for x in v) / len(v), 4),
                "wer": round(sum(x[1] for x in v) / len(v), 4),
            }
            for k, v in by_cond.items()
        },
    }


def eval_extended_suites(ocr: OCRService, *, include_urdu: bool = True) -> dict[str, Any]:
    english_prompts = [
        (
            "clean",
            [
                "State Bank held policy rate steady today",
                "Karachi desks reported calm trading",
            ],
        ),
        (
            "dark_mode",
            [
                "Geneva water utility passed inspections",
                "Eastern pipelines remain safe today",
            ],
        ),
        (
            "jpeg_qf40",
            [
                "Heavy rainfall recorded in Lahore today",
                "Drainage crews opened main roads",
            ],
        ),
        (
            "blur_lowcon",
            [
                "Hospital denies quarantine rumors online",
                "Outpatient clinics remain open today",
            ],
        ),
        (
            "tilted_3deg",
            [
                "Election commission published polling dates",
                "District offices updated voter lists",
            ],
        ),
        (
            "meme_outlined",
            [
                "URGENT ALERT: Bridge repairs finished",
                "Normal traffic resumed this morning",
            ],
        ),
        (
            "ui_chrome",
            [
                "Fact Check: Fuel subsidy post is false",
                "Ministry confirmed no tariff changes",
            ],
        ),
    ]
    roman_urdu_prompts = [
        (
            "clean",
            [
                "Karachi mein aaj tez barish ka imkan hai",
                "Traffic police ne alert jari kar diya",
            ],
        ),
        (
            "dark_mode",
            [
                "Lahore ke mukhtalif ilaqon mein bijli band",
                "Wapda ne marammat ka kaam shuru kiya",
            ],
        ),
        (
            "jpeg_qf40",
            [
                "Peshawar mein schoolon ki chhuttiyon ka elan",
                "Sarkari notification jari nahi hua",
            ],
        ),
        (
            "blur_lowcon",
            [
                "Islamabad highway par traffic mamool par",
                "Kisi qisam ki bandish nahi lagai gayi",
            ],
        ),
        (
            "tilted_3deg",
            [
                "Quetta mein gas pressure kam hone ki shikayat",
                "Hakoomat ne tehqeeqat ka hukum diya",
            ],
        ),
        (
            "meme_outlined",
            [
                "KHABARDAR: Bank account band hone ki afwah",
                "Official bayan ke baghair yaqeen na karein",
            ],
        ),
    ]
    urdu_prompts = [
        (
            "clean",
            ["لاہور میں آج شدید بارش کا امکان ہے", "شہریوں کو احتیاط کی ہدایت کی گئی"],
        ),
        (
            "dark_mode",
            ["اسلام آباد میں تمام اسکول کھلے رہیں گے", "سرکاری اعلان جاری نہیں ہوا"],
        ),
        ("jpeg_qf40", ["کراچی میں بینک کھلے رہیں گے", "افواہوں پر یقین نہ کریں"]),
        (
            "blur_lowcon",
            ["پشاور میں ٹریفک معمول کے مطابق ہے", "کوئی سڑک بند نہیں کی گئی"],
        ),
        (
            "tilted_3deg",
            ["کوئٹہ میں گیس کا مسئلہ حل کر دیا گیا", "حکومت نے رپورٹ طلب کر لی"],
        ),
    ]

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ocr_suite_") as tmp:
        tmp_dir = Path(tmp)

        for suite_name, prompts in (
            ("english_truetype", english_prompts),
            ("roman_urdu", roman_urdu_prompts),
        ):
            by_cond: dict[str, dict[str, Any]] = {}
            cers: list[float] = []
            wers: list[float] = []
            for idx, (cond, lines) in enumerate(prompts):
                ext = "jpg" if cond == "jpeg_qf40" else "png"
                out_path = tmp_dir / f"{suite_name}_{idx}_{cond}.{ext}"
                chrome = ("10:42 PM", "Reply  Share  142 likes") if cond == "ui_chrome" else ()
                itype = _render_case(
                    out_path,
                    lines,
                    condition=cond,
                    chrome_lines=chrome,
                )
                res = ocr.extract(out_path, input_type=itype)
                ref = "\n".join(lines)
                cer = character_error_rate(ref, res.cleaned_text)
                wer = word_error_rate(ref, res.cleaned_text)
                cers.append(cer)
                wers.append(wer)
                by_cond[cond] = {
                    "cer": cer,
                    "wer": wer,
                    "status": res.status.value,
                    "confidence": res.confidence,
                    "tokens": res.alphabetic_token_count,
                    "cleaned_text": res.cleaned_text,
                }
            results[suite_name] = {
                "samples": len(prompts),
                "mean_cer": round(sum(cers) / max(1, len(cers)), 4),
                "mean_wer": round(sum(wers) / max(1, len(wers)), 4),
                "by_condition": by_cond,
            }

        # Noise & blank anti-hallucination guard checks
        guards: dict[str, Any] = {}
        blank_path = tmp_dir / "blank.png"
        Image.new("RGB", (640, 320), (248, 248, 248)).save(blank_path, format="PNG")
        grad_arr = np.tile(np.linspace(20, 220, 640, dtype=np.uint8), (320, 1))
        grad_path = tmp_dir / "gradient.png"
        Image.fromarray(np.stack([grad_arr, grad_arr, grad_arr], axis=2)).save(
            grad_path, format="PNG"
        )
        noise_rng = np.random.default_rng(42)
        noise_arr = noise_rng.integers(0, 256, size=(320, 640, 3), dtype=np.uint8)
        noise_path = tmp_dir / "noise.jpg"
        Image.fromarray(noise_arr).save(noise_path, format="JPEG", quality=75)
        for label, gpath in (
            ("blank", blank_path),
            ("gradient", grad_path),
            ("random_noise", noise_path),
        ):
            gres = ocr.extract(gpath, input_type=InputType.IMAGE)
            guards[label] = {
                "status": gres.status.value,
                "cleaned_text_len": len(gres.cleaned_text),
                "hallucinated": bool(gres.cleaned_text.strip()),
            }
        results["noise_guards"] = guards

        # Urdu script OCR evaluation (runs automatically when arabic.pth is cached locally)
        arabic_weights = REPO_ROOT / "model_artifacts" / "ocr" / "easyocr" / "arabic.pth"
        if (
            include_urdu
            and arabic_weights.is_file()
            and (pil_features.check("raqm") or os.name == "nt")
        ):
            urdu_by_cond: dict[str, dict[str, Any]] = {}
            u_cers: list[float] = []
            u_wers: list[float] = []
            for idx, (cond, lines) in enumerate(urdu_prompts):
                ext = "jpg" if cond == "jpeg_qf40" else "png"
                out_path = tmp_dir / f"urdu_{idx}_{cond}.{ext}"
                itype = _render_case(
                    out_path,
                    lines,
                    condition=cond,
                    font_size=34,
                    font_names=("arial.ttf", "tahoma.ttf", "DejaVuSans.ttf"),
                    rtl=True,
                )
                ures = ocr.extract(out_path, input_type=itype)
                ref = "\n".join(lines)
                cer = character_error_rate(ref, ures.cleaned_text)
                wer = word_error_rate(ref, ures.cleaned_text)
                u_cers.append(cer)
                u_wers.append(wer)
                urdu_by_cond[cond] = {
                    "cer": cer,
                    "wer": wer,
                    "status": ures.status.value,
                    "confidence": ures.confidence,
                    "tokens": ures.alphabetic_token_count,
                    "warnings": ures.warnings,
                    "cleaned_text": ures.cleaned_text,
                }
            results["urdu_script"] = {
                "samples": len(urdu_prompts),
                "mean_cer": round(sum(u_cers) / max(1, len(u_cers)), 4),
                "mean_wer": round(sum(u_wers) / max(1, len(u_wers)), 4),
                "by_condition": urdu_by_cond,
            }
        else:
            reason = (
                "model_artifacts/ocr/easyocr/arabic.pth not yet cached locally"
                if not arabic_weights.is_file()
                else "RTL text shaping unavailable (Pillow lacks libraqm on non-Windows host)"
            )
            results["urdu_script"] = {"skipped": reason}

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive OCR evaluation suite.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--skip-urdu", action="store_true", help="Skip Urdu script suite.")
    args = parser.parse_args()

    started = time.perf_counter()
    ocr = OCRService(OCRConfig(auto_detect_urdu=not args.skip_urdu))
    report = {
        "ocr_eval_legacy": eval_existing_ocr_eval(ocr),
        **eval_extended_suites(ocr, include_urdu=not args.skip_urdu),
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
