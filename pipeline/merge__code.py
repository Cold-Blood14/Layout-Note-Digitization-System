from pathlib import Path

root = Path(".")
output_file = "all_code.txt"

with open(output_file, "w", encoding="utf-8") as out:
    for file in sorted(root.rglob("*.py")):
        out.write("\n" + "=" * 80 + "\n")
        out.write(f"FILE: {file}\n")
        out.write("=" * 80 + "\n\n")

        try:
            with open(file, "r", encoding="utf-8") as f:
                out.write(f.read())
        except Exception as e:
            out.write(f"[ERROR READING FILE: {e}]")

        out.write("\n\n")