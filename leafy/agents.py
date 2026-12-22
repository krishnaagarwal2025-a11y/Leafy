"""Run a validation preview or the complete vision-language experiment."""

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.consensus import read_neighbors
from leafy.reevaluate import evaluate

GPT = "gpt-4o"
QWEN = "qwen2.5vl:7b"
AGENTS = (GPT, QWEN)
GEMINI = "gemini-helium"
GROQ = "qwen/qwen3.8-27b"
CLOUD_AGENTS = (GEMINI, GROQ)
API_KEYS = {GPT: "OPENAI_API_KEY", GEMINI: "GEMINI_API_KEY", GROQ: "GROQ_API_KEY"}
OUTPUT = Path("artifacts/agents")
ROOT = Path("data/raw/appleleaf9")
TIMINGS = Path("results/request_times.json")
NEW_TIMINGS = {}
SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "properties": {label: {"type": "number"} for label in LABELS},
            "required": list(LABELS),
            "additionalProperties": False,
        },
        "rationale": {"type": "string"},
    },
    "required": ["scores", "rationale"],
    "additionalProperties": False,
}
PROMPT = (
    "Classify this apple leaf. Give a nonnegative relative likelihood for every label "
    f"({', '.join(LABELS)}), summing to 1, with one highest score. "
    "Black rot includes frogeye leaf spot. Give one brief sentence describing "
    "visible evidence for the diagnosis. Return JSON with scores and rationale."
)


def parse_answer(answer):
    scores = answer.get("scores") if isinstance(answer, dict) else None
    if not isinstance(scores, dict) or set(scores) != set(LABELS):
        raise ValueError("Expected exactly six class scores")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in scores.values()):
        raise ValueError("Invalid agent scores")
    total = sum(scores.values())
    rationale = answer.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Missing visual rationale")
    winner = max(scores, key=scores.get)
    if not 0 < total < math.inf or list(scores.values()).count(scores[winner]) != 1:
        raise ValueError("Expected a unique highest score")
    probabilities = {label: scores[label] / total for label in LABELS}
    return {"predicted_label": winner, "confidence": probabilities[winner],
            "probabilities": probabilities, "rationale": rationale.strip()}


def request_answer(model, prompt, image, *, api_key=None):
    headers = {"Content-Type": "application/json", "User-Agent": "Leafy/1.0 (Python; apple leaf research)"}
    if model in (GPT, GROQ):
        url = ("https://api.openai.com/v1/chat/completions" if model == GPT
               else "https://api.groq.com/openai/v1/chat/completions")
        headers["Authorization"] = "Bearer " + (api_key or os.environ[API_KEYS[model]])
        content = [{"type": "text", "text": prompt},
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}]
        payload = {
            "model": model, "temperature": 0,
            "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "leaf_diagnosis", "strict": True, "schema": SCHEMA}},
        }
        if model == GPT:
            payload["store"] = False
        else:
            payload.update(reasoning_effort="none", max_completion_tokens=512)
    elif model == GEMINI:
        url = "https://generativelanguage.googleapis.com/v1beta/interactions"
        headers["x-goog-api-key"] = api_key or os.environ[API_KEYS[model]]
        headers["Api-Revision"] = "2026-05-20"
        payload = {
            "model": model,
            "input": [{"type": "text", "text": prompt},
                      {"type": "image", "data": image, "mime_type": "image/jpeg"}],
            "response_format": {"type": "text", "mime_type": "application/json", "schema": SCHEMA},
            "generation_config": {"thinking_level": "minimal", "max_output_tokens": 1024},
            "store": False,
        }
    elif model == QWEN:
        port = int(os.getenv("LEAFY_OLLAMA_PORT", "11434"))
        url = f"http://127.0.0.1:{port}/api/chat"
        payload = {
            "model": QWEN, "stream": False, "format": SCHEMA,
            "options": {"temperature": 0, "num_predict": 256, "num_ctx": 2048,
                        "num_batch": 64, "use_mmap": True},
            "messages": [{"role": "user", "content": prompt, "images": [image]}],
        }
    else:
        raise ValueError("Unknown vision agent")
    request = Request(url, data=json.dumps(payload).encode(), headers=headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=300) as response:
                data = json.load(response)
            break
        except HTTPError as error:
            if model in CLOUD_AGENTS and error.code in (502, 503, 504) and attempt < 2:
                error.close()
                delay = 10 * (2 ** attempt)
                print(f"{model} returned HTTP {error.code}. Retrying in {delay}s.", flush=True)
                time.sleep(delay)
                continue
            if model in CLOUD_AGENTS and error.code == 429:
                retry_after = error.headers.get("Retry-After", "30") if error.headers else "30"
                try:
                    delay = float(retry_after)
                except ValueError:
                    delay = 30
                if attempt < 2 and 0 <= delay <= 60:
                    error.close()
                    print(f"{model} reached a rate limit; retrying in {delay + 1:g}s.", flush=True)
                    time.sleep(delay + 1)
                    continue
                hint = f" Retry after {delay:g}s." if error.headers and error.headers.get("Retry-After") else ""
                raise RuntimeError(f"{model} quota reached.{hint} Rerun after your quota resets to resume from cache.") from error
            detail = error.read(350).decode(errors="replace")
            key_name = API_KEYS.get(model)
            secret = api_key or (key_name and os.environ.get(key_name))
            if secret:
                detail = detail.replace(secret, "[redacted]")
            raise RuntimeError(f"{model} returned HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Cannot reach {model}: {error}") from error
    if model == GEMINI:
        if data.get("status") != "completed":
            raise ValueError(f"{model} returned an incomplete interaction")
        content = "".join(
            part["text"]
            for step in data.get("steps", []) if step.get("type") == "model_output"
            for part in step.get("content", []) if part.get("type") == "text"
        )
    elif model in (GPT, GROQ):
        content = data["choices"][0]["message"].get("content")
    else:
        content = data["message"].get("content")
    if not content:
        raise ValueError(f"{model} returned no diagnosis")
    return json.loads(content)


def predict(model, path, context="", *, cache_only=False, snapshot=None, root=None, output=None):
    # Only send re-encoded image pixels, never the label-bearing filename.
    root = root or ROOT
    source = (root / path).resolve()
    if not source.is_relative_to(root.resolve()):
        raise ValueError("Image outside dataset")
    buffer = io.BytesIO()
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        image.save(buffer, format="JPEG", quality=92)
    prompt = PROMPT + context
    signature = json.dumps([model, prompt, SCHEMA], sort_keys=True).encode()
    key = hashlib.sha256(signature + buffer.getvalue()).hexdigest()
    if snapshot is not None:
        return parse_answer(snapshot[key]) if key in snapshot else None
    cache = (output or OUTPUT) / "cache" / (key + ".json")
    if cache.exists():
        return parse_answer(json.loads(cache.read_text(encoding="utf-8")))
    if cache_only:
        return None
    encoded = base64.b64encode(buffer.getvalue()).decode()
    start = time.perf_counter()
    try:
        answer = request_answer(model, prompt, encoded)
        elapsed = time.perf_counter() - start
        result = parse_answer(answer)
    except ValueError as error:
        raise ValueError(f"{model} returned invalid output for {path}: {error}") from error
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=cache.parent, delete=False, encoding="utf-8") as file:
        json.dump(answer, file)
    Path(file.name).replace(cache)
    if model in CLOUD_AGENTS:
        phase = "initial" if not context else ("review" if "Similarity-weighted" in context else "blind")
        NEW_TIMINGS[key] = dict(model=model, phase=phase, path=path, seconds=round(elapsed, 6))
    return result


def review_prompt(case, model, blind=False):
    context = f" Re-examine the image. Your initial answer was {case[model]}. "
    if not blind:
        context += ("Similarity-weighted label support from five training photos is "
                    + json.dumps({k: round(v, 3) for k, v in case["support"].items()})
                    + ". Neighbors can be misleading. ")
    return context + "Revise only if visible symptoms support it."


def recheck(cases, models=AGENTS, *, max_new=None, blind=False):
    new_count = 0
    for case in cases:
        for model in models:
            context = review_prompt(case, model, blind)
            result = predict(model, case["path"], context, cache_only=True)
            if result is None:
                if max_new is not None and new_count >= max_new:
                    continue
                result = predict(model, case["path"], context)
                new_count += 1
            case[model + "_views"] = [result["probabilities"]]
            case[model + "_rationale"] = result["rationale"]


def cloud_progress(snapshot=None):
    """Summarize validated first-pass cache entries without sending requests."""
    queries, _ = read_neighbors()
    rows = []
    for query in queries:
        row = {k: query[k] for k in ("path", "split", "true_label")}
        for model in CLOUD_AGENTS:
            result = predict(model, query["path"], cache_only=True, snapshot=snapshot)
            row[model] = result["predicted_label"] if result else ""
        rows.append(row)
    target = OUTPUT / "cloud" / "progress.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for model in CLOUD_AGENTS:
        done = [r for r in rows if r[model]]
        print(model, len(done), "/", len(rows), "by class:",
              {label: sum(r["true_label"] == label for r in done) for label in LABELS})
    print("Paired:", sum(bool(r[GEMINI] and r[GROQ]) for r in rows))


def run(models, full, *, max_new=None, paired_review=None):
    queries, _ = read_neighbors()
    if {q["split"] for q in queries} != {"validation", "test"}:
        raise ValueError("Expected only validation and test queries")
    if not full:
        queries = [next(q for q in queries if q["split"] == "validation")]
    elif all(model in CLOUD_AGENTS for model in models):
        # Interleave classes and splits so quota-limited batches cover diverse leaves.
        groups = {}
        for q in queries:
            groups.setdefault((q["split"], q["true_label"]), []).append(q)
        queries = [q for i in range(max(map(len, groups.values())))
                   for group in groups.values() for q in group[i:i+1]]
    output = OUTPUT / "cloud" if all(model in CLOUD_AGENTS for model in models) else OUTPUT
    output = output / ("full" if full else "preview")
    output.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for model in models:
        rows = {}
        new_count = 0
        for i, query in enumerate(queries, 1):
            path = query["path"]
            result = predict(model, path, cache_only=True) if max_new is not None else None
            if result is None:
                if max_new is not None and new_count >= max_new:
                    if paired_review is not None:
                        raise RuntimeError("Paired evaluation requires complete initial predictions")
                    return
                result = predict(model, path)
                new_count += 1
            rows[path] = {"path": path, "split": query["split"], "true_label": query["true_label"],
                          **result, "probabilities": json.dumps(result["probabilities"])}
            print(f"{model} {i}/{len(queries)}: {result['predicted_label']} ({result['confidence']:.2f})", flush=True)
        predictions[model] = rows
        target = output / (model.replace(":", "-").replace("/", "-") + ".csv")
        with target.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(rows.values())
    if full and len(models) == 2:
        review = paired_review or (lambda cases: recheck(cases, models))
        return evaluate(queries, predictions, models, review, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = {"qwen": (QWEN,), "gpt": (GPT,), "both": AGENTS,
               "gemini": (GEMINI,), "groq": (GROQ,), "cloud": CLOUD_AGENTS}
    parser.add_argument("--agent", choices=choices, default="qwen")
    parser.add_argument("--full", action="store_true", help="Process all validation/test images")
    parser.add_argument("--progress", action="store_true", help="Export cloud cache coverage offline")
    args = parser.parse_args()
    if args.progress:
        cloud_progress()
        raise SystemExit(0)
    models = choices[args.agent]
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8-sig",
                override=False, interpolate=False)
    missing = [API_KEYS[model] for model in models if model in API_KEYS and not os.getenv(API_KEYS[model], "").strip()]
    if missing:
        parser.error(f"Set the following environment variables: {', '.join(missing)}")
    run(models, args.full)
