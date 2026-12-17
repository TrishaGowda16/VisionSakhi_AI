import os

ROOT = os.getcwd()

EXCLUDE = {
    "venv", ".venv", "__pycache__",
    "dataset", ".git", "node_modules"
}

output = []

for current, dirs, files in os.walk(ROOT):
    dirs[:] = sorted(d for d in dirs if d not in EXCLUDE)

    level = current.replace(ROOT, "").count(os.sep)
    indent = "    " * level

    output.append(indent + os.path.basename(current) + "/")

    for filename in sorted(files):
        output.append("    " * (level + 1) + filename)

output_path = os.path.join(ROOT, "clean_project_structure.txt")

with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n".join(output))

print("Clean project structure created!")
print("Saved at:", output_path)