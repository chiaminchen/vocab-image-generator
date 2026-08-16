"""Generate vocabulary illustrations from a TSV file using a Gemini image model.

For every row in the input TSV the script builds an illustration prompt from the
``Definition`` column and writes the result to ``<Image Name>.png`` in the output
directory. Existing images are skipped, and rate-limit responses (HTTP 429) are
retried with exponential backoff.

All settings are read from a ``.env`` file (see ``.env.example``).
"""

from __future__ import annotations

import csv
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# --- Prompt -----------------------------------------------------------------

STYLE = (
    "Mid-century modern children's book illustration style, Mary Blair aesthetic, "
    "flat 2D shapes, bright cheerful pastel and primary colors, cute naive art, "
    "simple dot-eye characters, geometric environment elements, heavy grainy "
    "stipple texture overlay, risograph print effect, whimsical and joyful "
    "atmosphere, seamless full-bleed composition extending completely to the image edges, "
    "no frame, no borders, no margins."
)
NEGATIVE = (
    "NO TEXT, NO ENGLISH LETTER, NO words, NO photorealism, NO realistic details, "
    "NO photography."
)
SCALE_BACKGROUND = "1:1 aspect ratio, square image, minimalist solid background."


def build_prompt(subject: str) -> str:
    """Compose the full image prompt for a single subject."""
    return (
        f"Subject: {subject}\n"
        f"Scale & Background: {SCALE_BACKGROUND}\n"
        f"Style: {STYLE}\n"
        f"{NEGATIVE}"
    )


# --- Configuration ----------------------------------------------------------


@dataclass(frozen=True)
class Config:
    api_key: str
    model: str
    input_tsv: Path
    output_dir: Path
    example_column: str
    def_en_column: str
    image_name_column: str
    max_attempts: int
    base_backoff: float
    max_backoff: float
    request_delay: float


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def load_config() -> Config:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in."
        )

    input_tsv = Path(os.getenv("INPUT_TSV", "_definition_image.tsv").strip())
    if not input_tsv.is_file():
        raise ConfigError(f"Input TSV not found: {input_tsv}")

    return Config(
        api_key=api_key,
        model=os.getenv("MODEL", "gemini-3.1-flash-image").strip(),
        input_tsv=input_tsv,
        output_dir=Path(os.getenv("OUTPUT_DIR", "images").strip()),
        example_column=os.getenv("EXAMPLE_COLUMN", "example").strip(),
        def_en_column=os.getenv("DEF_EN_COLUMN", "def_en").strip(),
        image_name_column=os.getenv("IMAGE_NAME_COLUMN", "word").strip(),
        max_attempts=_env_int("MAX_ATTEMPTS", 10),
        base_backoff=_env_float("BASE_BACKOFF_SECONDS", 2.0),
        max_backoff=_env_float("MAX_BACKOFF_SECONDS", 60.0),
        request_delay=_env_float("REQUEST_DELAY_SECONDS", 0.0),
    )


# --- TSV parsing ------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    subject: str
    image_name: str


def _normalize(value: str) -> str:
    return value.strip().lower()


def _resolve_column(spec: str, header: list[str] | None, fallback_index: int) -> int:
    """Resolve a column spec (header name or integer index) to a 0-based index."""
    if header is not None:
        wanted = _normalize(spec)
        for idx, name in enumerate(header):
            if _normalize(name) == wanted:
                return idx
    if spec.isdigit():
        return int(spec)
    return fallback_index


def _looks_like_header(fields: list[str], cfg: Config) -> bool:
    normalized = {_normalize(f) for f in fields}
    return (
        _normalize(cfg.example_column) in normalized
        and _normalize(cfg.def_en_column) in normalized
        and _normalize(cfg.image_name_column) in normalized
    )


def parse_rows(cfg: Config) -> list[Row]:
    """Read the TSV into Row records, handling headers and a leading index column."""
    with cfg.input_tsv.open(newline="", encoding="utf-8") as handle:
        records = [
            row
            for row in csv.reader(handle, delimiter="\t")
            if any(c.strip() for c in row)
        ]

    if not records:
        return []

    header: list[str] | None = None
    if _looks_like_header(records[0], cfg):
        header = records[0]
        records = records[1:]

    # Auto-skip a leading pure-integer index column when there is no header.
    leading_offset = 0
    if (
        header is None
        and records
        and all(len(r) >= 3 and r[0].strip().isdigit() for r in records)
    ):
        leading_offset = 1

    example_idx = _resolve_column(cfg.example_column, header, 0 + leading_offset)
    def_en_idx = _resolve_column(cfg.def_en_column, header, 1 + leading_offset)
    img_idx = _resolve_column(cfg.image_name_column, header, 2 + leading_offset)

    rows: list[Row] = []
    for line_no, record in enumerate(records, start=2 if header else 1):
        if max(example_idx, def_en_idx, img_idx) >= len(record):
            print(f"  ! Skipping malformed row {line_no}: {record}", file=sys.stderr)
            continue
        example = record[example_idx].strip() if example_idx < len(record) else ""
        def_en = record[def_en_idx].strip() if def_en_idx < len(record) else ""
        subject = f"{example} {def_en}".strip()
        image_name = record[img_idx].strip()
        image_name = image_name.removeprefix("<img src='").removesuffix("'>").removesuffix(".jpg")
        if not subject or not image_name:
            print(f"  ! Skipping row {line_no} with empty field", file=sys.stderr)
            continue
        rows.append(Row(subject=subject, image_name=image_name))
    return rows


# --- Image generation -------------------------------------------------------


def _is_rate_limit(exc: errors.APIError) -> bool:
    return getattr(exc, "code", None) == 429


def _backoff_seconds(cfg: Config, attempt: int) -> float:
    delay = min(cfg.base_backoff * (2**attempt), cfg.max_backoff)
    return delay + random.uniform(0, delay * 0.25)  # jitter


def _extract_image_data(
    response: types.GenerateContentResponse,
) -> tuple[bytes, str] | None:
    if not response.candidates:
        return None
    content = response.candidates[0].content
    if content is None or content.parts is None:
        return None
    for part in content.parts:
        inline = part.inline_data
        if inline is not None and inline.data and inline.mime_type:
            return inline.data, inline.mime_type
    return None


def generate_image(
    client: genai.Client, cfg: Config, subject: str
) -> tuple[bytes, str]:
    """Call the model with exponential backoff on rate limits; return (image_bytes, extension)."""
    prompt = build_prompt(subject)
    last_error: Exception | None = None

    for attempt in range(cfg.max_attempts):
        try:
            response = client.models.generate_content(
                model=cfg.model,
                contents=prompt,
            )
        except errors.APIError as exc:
            last_error = exc
            if _is_rate_limit(exc) and attempt < cfg.max_attempts - 1:
                wait = _backoff_seconds(cfg, attempt)
                print(
                    f"  · Rate limited (429). Retry {attempt + 1}/{cfg.max_attempts} "
                    f"in {wait:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(wait)
                continue
            raise
        else:
            img_data = _extract_image_data(response)
            if img_data is None:
                raise RuntimeError("Model returned no image data for this prompt.")

            image_bytes, mime_type = img_data
            if mime_type == "image/jpeg":
                ext = ".jpg"
            elif mime_type == "image/webp":
                ext = ".webp"
            elif mime_type == "image/png":
                ext = ".png"
            else:
                ext = ".png"

            return image_bytes, ext

    raise RuntimeError(
        f"Exhausted {cfg.max_attempts} attempts due to rate limiting."
    ) from last_error


# --- Orchestration ----------------------------------------------------------


def run(cfg: Config) -> int:
    rows = parse_rows(cfg)
    if not rows:
        print("No rows to process.")
        return 0

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=cfg.api_key)

    total = len(rows)
    created = skipped = failed = 0

    print(f"Processing {total} row(s) with model {cfg.model} -> {cfg.output_dir}/\n")

    for index, row in enumerate(rows, start=1):
        found = False
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            if (cfg.output_dir / f"{row.image_name}{ext}").exists():
                print(f"[{index}/{total}] {row.image_name}{ext} — skip (exists)")
                skipped += 1
                found = True
                break
        if found:
            continue

        label_prefix = f"[{index}/{total}] {row.image_name}"

        try:
            image_bytes, ext = generate_image(client, cfg, row.subject)
        except Exception as exc:  # noqa: BLE001 - report and continue with next row
            print(f"{label_prefix} — FAILED: {exc}", file=sys.stderr)
            failed += 1
            continue

        out_path = cfg.output_dir / f"{row.image_name}{ext}"
        out_path.write_bytes(image_bytes)
        print(f"{label_prefix}{ext} — done ({len(image_bytes):,} bytes)")
        created += 1

        if cfg.request_delay > 0 and index < total:
            time.sleep(cfg.request_delay)

    print(
        f"\nFinished. created={created} skipped={skipped} failed={failed} total={total}"
    )
    return 1 if failed else 0


def main() -> None:
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(2)

    try:
        sys.exit(run(cfg))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
