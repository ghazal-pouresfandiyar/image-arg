import copy
import json
import re
from pathlib import Path
from statistics import mean

EVALUATIONS_FILE = "backup_temp_files/evaluations Amirmasoud_missed_coverage.json"
OUTPUT_COPY_FILE = "backup_temp_files/evaluations Amirmasoud.json"

# Map each model output JSON file to its model key in evaluations Ghazal.json
MODEL_OUTPUT_FILES = {
    "models/output_model/llava_outputs.json": "llava",
    "models/output_model/minicpm-v_outputs.json": "minicpm",
    "models/output_model/nemotron-3-nano-omni-30b-a3b-reasoning_outputs.json": "nemotron",
}

COVERAGE_KEY_PATTERN = re.compile(r"^premise_coverage_\d+$")


def main() -> None:
    eval_path = Path(EVALUATIONS_FILE)
    with eval_path.open("r", encoding="utf-8") as f:
        original_eval_data = json.load(f)

    # Keep the original JSON untouched and work on a deep copy
    updated_eval_data = copy.deepcopy(original_eval_data)
    evaluations = updated_eval_data.get("evaluations", {})

    for output_filename, model_key in MODEL_OUTPUT_FILES.items():
        output_path = Path(output_filename)
        if not output_path.exists():
            print(f"[SKIP] {output_filename} not found.")
            continue

        with output_path.open("r", encoding="utf-8") as f:
            model_outputs = json.load(f)

        print(f"=== File: {output_filename} (model: '{model_key}') ===")
        entry_means = []

        for item in model_outputs:
            image_id = str(item.get("image_id", ""))
            premises = item.get("parsed_output", {}).get("premises", [])
            total_premises = len(premises)

            model_eval = evaluations.get(image_id, {}).get(model_key)
            if not model_eval:
                print(f"  image_id={image_id}: no evaluation found -> skipped")
                continue

            coverage_keys = [
                k
                for k, v in model_eval.items()
                if COVERAGE_KEY_PATTERN.match(k) and isinstance(v, (int, float))
            ]

            # For nemotron, only calculate when format_adherence is "Perfect"; leave as-is otherwise
            if model_key == "nemotron" and model_eval.get("format_adherence") != "Perfect":
                print(
                    f"  image_id={image_id}: format_adherence='{model_eval.get('format_adherence')}' -> kept as-is"
                )
                continue

            if total_premises == 0:
                print(f"  image_id={image_id}: 0 premises -> kept as-is")
                continue

            converted_values = []
            for k in coverage_keys:
                pct = round((float(model_eval[k]) / total_premises) * 100, 2)
                model_eval[k] = pct
                converted_values.append(pct)

            if converted_values:
                avg_pct = round(mean(converted_values), 2)
                entry_means.append(avg_pct)
                print(
                    f"  image_id={image_id} (total_premises={total_premises}): {dict(zip(coverage_keys, converted_values))}"
                )

        if entry_means:
            print(
                f"--> Summary for {output_filename}: count={len(entry_means)}, mean_pct={mean(entry_means):.2f}%\n"
            )
        else:
            print(f"--> Summary for {output_filename}: no valid percentages calculated.\n")

    copy_path = Path(OUTPUT_COPY_FILE)
    copy_path.parent.mkdir(parents=True, exist_ok=True)
    with copy_path.open("w", encoding="utf-8") as f:
        json.dump(updated_eval_data, f, indent=2, ensure_ascii=False)

    print(f"Saved updated copy to '{OUTPUT_COPY_FILE}'.")


if __name__ == "__main__":
    main()