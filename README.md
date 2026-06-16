# Vocab Image Generator

Generate vocabulary illustrations from a TSV file using Google's
`gemini-3.1-flash-image` model. Each row becomes a square children's-book-style
illustration saved as `<Image Name>.png`.

## Features

- Uses the `gemini-3.1-flash-image` model (configurable).
- All settings live in `.env`.
- Skips rows whose `.png` already exists, so reruns are cheap and resumable.
- Exponential backoff with jitter on rate limits (HTTP 429), up to 10 attempts.
- Tolerates a leading row-index column and/or a header row in the TSV.

## Input format

A tab-separated file. The script reads a **Definition** column and an
**Image Name** column. Both of these layouts work out of the box:

```
A cab is a car you pay to drive you somewhere.	cab
```

```
1	A cab is a car you pay to drive you somewhere.	cab
```

(The leading integer index is detected and skipped automatically. If your file
has a header row containing `Definition` and `Image Name`, those names are used.)

## Setup

```bash
cp .env.example .env
# edit .env and set GEMINI_API_KEY
uv sync
```

## Run

```bash
uv run python main.py
```

Output `.png` files are written to the directory named by `OUTPUT_DIR`
(default `images/`).

## Configuration (`.env`)

| Variable                | Default                  | Description                              |
| ----------------------- | ------------------------ | ---------------------------------------- |
| `GEMINI_API_KEY`        | —                        | **Required.** Gemini API key.            |
| `MODEL`                 | `gemini-3.1-flash-image` | Image generation model.                  |
| `INPUT_TSV`             | `_definition_image.tsv`  | Source TSV path.                         |
| `OUTPUT_DIR`            | `images`                 | Where `.png` files are written.          |
| `DEFINITION_COLUMN`     | `Definition`             | Header name or 0-based index.            |
| `IMAGE_NAME_COLUMN`     | `Image Name`             | Header name or 0-based index.            |
| `MAX_ATTEMPTS`          | `10`                     | Max attempts per image on 429.           |
| `BASE_BACKOFF_SECONDS`  | `2`                      | Backoff base; delay = base · 2^attempt.  |
| `MAX_BACKOFF_SECONDS`   | `60`                     | Backoff cap.                             |
| `REQUEST_DELAY_SECONDS` | `0`                      | Fixed pause between successful requests. |

## Prompt

Each image is generated from:

```
Subject: <Definition>
Scale & Background: 1:1 aspect ratio, square image, minimalist solid background.
Style: mid-century modern children's book illustration style, Mary Blair aesthetic, ...
NO TEXT, NO ENGLISH LETTER, NO words, NO photorealism, NO realistic details, NO photography.
```
