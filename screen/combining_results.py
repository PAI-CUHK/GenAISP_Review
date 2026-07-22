from pathlib import Path
import json

base_dir = Path("/media/disk1/huiziyu/AIPatientReview/AIPatientReview_Server/LabelResults")

input_groups = ["Admin", "1", "2", "3", "4", "5", "6", "7"]
input_filename = "human_labels_inclusion_only_latest.jsonl"

output_dir = base_dir / "Full"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "human_labels_inclusion_only_latest_full.jsonl"

total_lines = 0
group_counts = {}

with output_path.open("w", encoding="utf-8") as fout:
    for group in input_groups:
        input_path = base_dir / group / input_filename

        if not input_path.exists():
            raise FileNotFoundError(f"Missing input file: {input_path}")

        group_line_count = 0

        with input_path.open("r", encoding="utf-8") as fin:
            for line_number, line in enumerate(fin, start=1):
                line = line.strip()

                if not line:
                    continue

                # Validate that each line is valid JSON
                try:
                    json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"Invalid JSON in {input_path}, line {line_number}: {e}"
                    )

                fout.write(line + "\n")
                group_line_count += 1
                total_lines += 1

        group_counts[group] = group_line_count
        print(f"[OK] {group}: {group_line_count} lines")

print("\n[DONE] Combined JSONL saved to:")
print(output_path)
print(f"Total lines: {total_lines}")

print("\nLine counts by source:")
for group, count in group_counts.items():
    print(f"  {group}: {count}")