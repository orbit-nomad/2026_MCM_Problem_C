#!/usr/bin/env python3
"""Generate crisp 256x256 transparent duotone icons for the MCM 2026 Problem C LaTeX framework."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

OUT = Path(__file__).resolve().parent / "icons"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

STROKE = "#1E3A5F"

ICONS = {
    "data_sources": (
        "#DBEAFE",
        """
        <ellipse cx="110" cy="64" rx="58" ry="20" fill="{fill}" stroke="{stroke}" stroke-width="11"/>
        <path d="M52 64 v42 c0 11 26 20 58 20 s58-9 58-20 V64" fill="{fill}" stroke="{stroke}" stroke-width="11"/>
        <path d="M52 106 v42 c0 11 26 20 58 20 s58-9 58-20 v-42" fill="none" stroke="{stroke}" stroke-width="11"/>
        <circle cx="176" cy="176" r="42" fill="#EFF6FF" stroke="{stroke}" stroke-width="11"/>
        <polyline points="154,190 170,174 182,182 198,160" fill="none" stroke="#2563EB" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
        """,
    ),
    "preprocessing": (
        "#CFFAFE",
        """
        <polygon points="44,54 212,54 148,132 148,198 108,214 108,132" fill="{fill}" stroke="{stroke}" stroke-width="11" stroke-linejoin="round"/>
        <path d="M188 148 l6 16 16 6 -16 6 -6 16 -6-16 -16-6 16-6 z" fill="#0891B2" stroke="{stroke}" stroke-width="6" stroke-linejoin="round"/>
        <line x1="76" y1="84" x2="180" y2="84" stroke="{stroke}" stroke-width="9" stroke-linecap="round"/>
        """,
    ),
    "bfe_bayes": (
        "#EDE9FE",
        """
        <path d="M36 188 C74 188 86 64 128 64 C170 64 182 188 220 188 Z" fill="{fill}" stroke="{stroke}" stroke-width="11" stroke-linejoin="round"/>
        <line x1="30" y1="188" x2="226" y2="188" stroke="{stroke}" stroke-width="11" stroke-linecap="round"/>
        <line x1="128" y1="64" x2="128" y2="188" stroke="#7C3AED" stroke-width="9" stroke-dasharray="12 10" stroke-linecap="round"/>
        <line x1="88" y1="138" x2="168" y2="138" stroke="#7C3AED" stroke-width="9" stroke-linecap="round"/>
        <circle cx="88" cy="138" r="8" fill="#7C3AED"/>
        <circle cx="168" cy="138" r="8" fill="#7C3AED"/>
        """,
    ),
    "rule_compare": (
        "#FEF3C7",
        """
        <line x1="128" y1="46" x2="128" y2="206" stroke="{stroke}" stroke-width="11" stroke-linecap="round"/>
        <line x1="86" y1="206" x2="170" y2="206" stroke="{stroke}" stroke-width="11" stroke-linecap="round"/>
        <line x1="56" y1="80" x2="200" y2="66" stroke="{stroke}" stroke-width="11" stroke-linecap="round"/>
        <path d="M56 80 L36 138 h46 z" fill="{fill}" stroke="{stroke}" stroke-width="9" stroke-linejoin="round"/>
        <path d="M200 66 L176 124 h46 z" fill="{fill}" stroke="{stroke}" stroke-width="9" stroke-linejoin="round"/>
        <circle cx="128" cy="73" r="11" fill="#D97706" stroke="{stroke}" stroke-width="7"/>
        """,
    ),
    "shap_tree": (
        "#D1FAE5",
        """
        <line x1="128" y1="66" x2="76" y2="128" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <line x1="128" y1="66" x2="180" y2="128" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <line x1="76" y1="128" x2="54" y2="188" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <line x1="76" y1="128" x2="104" y2="188" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <line x1="180" y1="128" x2="154" y2="188" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <line x1="180" y1="128" x2="204" y2="188" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <circle cx="128" cy="62" r="22" fill="{fill}" stroke="{stroke}" stroke-width="10"/>
        <circle cx="76" cy="128" r="18" fill="{fill}" stroke="{stroke}" stroke-width="10"/>
        <circle cx="180" cy="128" r="18" fill="{fill}" stroke="{stroke}" stroke-width="10"/>
        <circle cx="54" cy="190" r="14" fill="#10B981" stroke="{stroke}" stroke-width="9"/>
        <circle cx="104" cy="190" r="14" fill="#F43F5E" stroke="{stroke}" stroke-width="9"/>
        <circle cx="154" cy="190" r="14" fill="#10B981" stroke="{stroke}" stroke-width="9"/>
        <circle cx="204" cy="190" r="14" fill="#3B82F6" stroke="{stroke}" stroke-width="9"/>
        """,
    ),
    "lbg_runoff": (
        "#FFE4E6",
        """
        <rect x="40" y="42" width="176" height="172" rx="26" fill="{fill}" stroke="{stroke}" stroke-width="11"/>
        <path d="M68 176 Q82 88 188 76" fill="none" stroke="#E11D48" stroke-width="12" stroke-linecap="round"/>
        <line x1="68" y1="176" x2="190" y2="176" stroke="{stroke}" stroke-width="9" stroke-linecap="round"/>
        <line x1="68" y1="68" x2="68" y2="176" stroke="{stroke}" stroke-width="9" stroke-linecap="round"/>
        <circle cx="144" cy="92" r="13" fill="#FFFFFF" stroke="#E11D48" stroke-width="9"/>
        """,
    ),
    "pareto_sens": (
        "#E0F2FE",
        """
        <rect x="40" y="42" width="176" height="172" rx="26" fill="{fill}" stroke="{stroke}" stroke-width="11"/>
        <path d="M72 172 C88 112 126 84 188 76" fill="none" stroke="#0284C7" stroke-width="11" stroke-linecap="round"/>
        <circle cx="96" cy="120" r="11" fill="#0284C7"/>
        <circle cx="136" cy="92" r="13" fill="#F59E0B" stroke="{stroke}" stroke-width="6"/>
        <circle cx="176" cy="79" r="11" fill="#0284C7"/>
        <circle cx="122" cy="148" r="8" fill="#94A3B8"/>
        <circle cx="158" cy="138" r="8" fill="#94A3B8"/>
        """,
    ),
    "memo_output": (
        "#E2E8F0",
        """
        <rect x="48" y="38" width="136" height="178" rx="18" fill="{fill}" stroke="{stroke}" stroke-width="11"/>
        <line x1="78" y1="86" x2="154" y2="86" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <line x1="78" y1="120" x2="154" y2="120" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <line x1="78" y1="154" x2="128" y2="154" stroke="{stroke}" stroke-width="10" stroke-linecap="round"/>
        <circle cx="176" cy="176" r="40" fill="#FEF3C7" stroke="{stroke}" stroke-width="10"/>
        <polygon points="176,150 183,168 202,169 187,181 192,199 176,189 160,199 165,181 150,169 169,168" fill="#D97706" stroke="{stroke}" stroke-width="4" stroke-linejoin="round"/>
        """,
    ),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, (fill, body) in ICONS.items():
            svg = f"""<!doctype html><html><body style="margin:0;background:transparent;">
            <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
              {body.format(fill=fill, stroke=STROKE)}
            </svg></body></html>"""
            html = tmp_dir / f"{name}.html"
            out_png = OUT / f"{name}.png"
            html.write_text(svg, encoding="utf-8")
            res = subprocess.run(
                [
                    str(CHROME), "--headless=new", "--hide-scrollbars",
                    "--default-background-color=00000000",
                    "--window-size=256,256",
                    f"--screenshot={out_png}", html.as_uri(),
                ],
                capture_output=True, text=True, timeout=30,
            )
            if res.returncode != 0 or not out_png.exists():
                raise RuntimeError(f"Failed rendering {name}: {res.stderr}")
            print(f"Generated {out_png.name} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
