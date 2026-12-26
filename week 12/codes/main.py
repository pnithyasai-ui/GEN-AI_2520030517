
import json
import csv
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime

MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/generate"

TEMPERATURES = [0.0, 0.3, 0.7]
TOP_P = 0.9
NUM_PREDICT = 150

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

GOLDEN_FILE = BASE_DIR / "golden_set.json"


def load_questions():
    with open(GOLDEN_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        raise ValueError("golden_set.json is empty")

    return questions


def generate_response(question, temperature):
    payload = {
        "model": MODEL,
        "prompt": question,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": TOP_P,
            "num_predict": NUM_PREDICT
        }
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"}
    )

    start_time = time.perf_counter()

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    latency = (time.perf_counter() - start_time) * 1000

    return {
        "response": result.get("response", ""),
        "latency_ms": round(latency, 2),
        "input_tokens": result.get("prompt_eval_count", 0),
        "output_tokens": result.get("eval_count", 0)
    }


def calculate_coverage(response, keywords):
    if not keywords:
        return 0.0

    response = response.lower()

    matched = sum(
        1 for keyword in keywords
        if keyword.lower() in response
    )

    return round((matched / len(keywords)) * 100, 2)


def run_benchmark():
    questions = load_questions()
    results = []

    total_runs = len(questions) * len(TEMPERATURES)
    current_run = 0

    print("\nGENAI GENERATION SETTINGS BENCHMARK")
    print("-----------------------------------")
    print("Model:", MODEL)
    print("Questions:", len(questions))
    print("Temperatures:", TEMPERATURES)

    for temperature in TEMPERATURES:
        print(f"\nTesting temperature: {temperature}")

        for item in questions:
            current_run += 1

            print(
                f"Run {current_run}/{total_runs}: "
                f"Question {item['id']}"
            )

            try:
                generated = generate_response(
                    item["question"],
                    temperature
                )

                coverage = calculate_coverage(
                    generated["response"],
                    item["expected_keywords"]
                )

                results.append({
                    "question_id": item["id"],
                    "question": item["question"],
                    "temperature": temperature,
                    "response": generated["response"],
                    "keyword_coverage": coverage,
                    "latency_ms": generated["latency_ms"],
                    "input_tokens": generated["input_tokens"],
                    "output_tokens": generated["output_tokens"],
                    "status": "SUCCESS"
                })

            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                print("Error:", error)

                results.append({
                    "question_id": item["id"],
                    "question": item["question"],
                    "temperature": temperature,
                    "response": "",
                    "keyword_coverage": 0,
                    "latency_ms": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "status": "FAILED"
                })

    if not results:
        raise RuntimeError("No benchmark results were collected.")

    return results


def calculate_summary(results):
    summary = []

    for temperature in TEMPERATURES:
        rows = [
            row for row in results
            if row["temperature"] == temperature
            and row["status"] == "SUCCESS"
        ]

        if not rows:
            continue

        count = len(rows)

        summary.append({
            "temperature": temperature,
            "success_count": count,
            "quality": round(
                sum(row["keyword_coverage"] for row in rows) / count,
                2
            ),
            "latency": round(
                sum(row["latency_ms"] for row in rows) / count,
                2
            ),
            "output_tokens": round(
                sum(row["output_tokens"] for row in rows) / count,
                2
            )
        })

    return summary


def save_results(results, summary):
    results_file = OUTPUT_DIR / "benchmark_results.csv"

    with open(results_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    summary_file = OUTPUT_DIR / "generation_summary.csv"

    with open(summary_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nResults saved in outputs folder.")


def select_best_setting(summary):
    if not summary:
        raise RuntimeError("No successful configurations to compare.")

    min_latency = min(item["latency"] for item in summary)
    max_latency = max(item["latency"] for item in summary)

    for item in summary:
        if max_latency == min_latency:
            speed_score = 100
        else:
            speed_score = (
                (max_latency - item["latency"])
                / (max_latency - min_latency)
            ) * 100

        item["decision_score"] = round(
            0.7 * item["quality"] + 0.3 * speed_score,
            2
        )

    return max(summary, key=lambda item: item["decision_score"])


def write_adr(summary, best):
    adr_file = BASE_DIR / "ADR-001.md"

    lines = [
        "# ADR-001: Selection of Generation Defaults",
        "",
        "**Status:** Accepted",
        "**Release:** v0.2",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d')}",
        "",
        "## 1. Context",
        "",
        "Different LLM generation temperatures were tested "
        "using Ollama and llama3.2.",
        "",
        "## 2. Experimental Method",
        "",
        f"- Model: {MODEL}",
        f"- Temperatures: {TEMPERATURES}",
        f"- Top-p: {TOP_P}",
        f"- Maximum output tokens: {NUM_PREDICT}",
        "- Quality metric: Expected keyword coverage",
        "- Performance metric: Average latency",
        "- Decision formula: 70% quality + 30% speed",
        "",
        "## 3. Measured Evidence",
        "",
        "| Temperature | Quality (%) | Latency (ms) | Avg output tokens | Score |",
        "|---|---:|---:|---:|---:|"
    ]

    for item in summary:
        lines.append(
            f"| {item['temperature']} "
            f"| {item['quality']} "
            f"| {item['latency']} "
            f"| {item['output_tokens']} "
            f"| {item['decision_score']} |"
        )

    lines.extend([
        "",
        "## 4. Decision",
        "",
        f"Selected temperature: **{best['temperature']}**",
        "",
        f"Measured quality: {best['quality']}%",
        f"Measured average latency: {best['latency']} ms",
        f"Decision score: {best['decision_score']}",
        "",
        "## 5. Consequences",
        "",
        "- Generation defaults are based on measured results.",
        "- Quality and latency are considered together.",
        "- Results can be reproduced using main.py.",
        "- The decision can be reviewed when new models or "
        "test data are introduced.",
        "",
        "## 6. Release",
        "",
        "Release v0.2 includes generation benchmarking, "
        "measured configuration selection, and ADR-001."
    ])

    adr_file.write_text("\n".join(lines), encoding="utf-8")

    print("ADR-001.md updated successfully.")


def main():
    print("Checking Ollama connection...")

    try:
        results = run_benchmark()

        summary = calculate_summary(results)

        if not summary:
            raise RuntimeError("All generation configurations failed.")

        best = select_best_setting(summary)

        save_results(results, summary)

        write_adr(summary, best)

        print("\nBENCHMARK SUMMARY")
        print("-----------------")

        for item in summary:
            print(item)

        print("\nSELECTED GENERATION DEFAULT")
        print("Temperature:", best["temperature"])
        print("Quality:", best["quality"], "%")
        print("Latency:", best["latency"], "ms")

        print("\nWeek 12 completed!")
        print("Release: v0.2")

    except Exception as error:
        print("\nBenchmark failed:", error)


if __name__ == "__main__":
    main()
