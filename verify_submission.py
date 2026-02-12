#!/usr/bin/env python3
import os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REQ = [
    ("task_1", ["conv_net.md"]),
    ("task_2", ["transformer.md"]),
    ("task_3", ["ddos.md", "ddos_regression.py", "i_beroshvili25_91478_server.log.csv"]),
]

def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def strip_code_blocks(md: str) -> str:
    # Remove fenced code blocks for word counting
    return re.sub(r"```.*?```", "", md, flags=re.S)

def word_count_no_code(md: str) -> int:
    text = strip_code_blocks(md)
    words = re.findall(r"[A-Za-z0-9_]+", text)
    return len(words)

def find_md_images(md: str):
    # Matches ![alt](path)
    return re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)

def has_python_code(md: str) -> bool:
    return "```python" in md.lower()

def contains_any(md: str, phrases) -> bool:
    low = md.lower()
    return any(p.lower() in low for p in phrases)

def check_task1(md: str):
    notes = []
    wc = word_count_no_code(md)
    if wc < 200:
        notes.append(f"❌ word count < 200 (approx, excluding code): {wc}")
    else:
        notes.append(f"✅ word count ≥ 200 (approx, excluding code): {wc}")

    if not has_python_code(md):
        notes.append("❌ missing ```python code block")
    else:
        notes.append("✅ contains ```python code block")

    must = ["convolution", "kernel", "feature map", "pool", "relu"]
    miss = [m for m in must if m not in md.lower()]
    if miss:
        notes.append(f"⚠️ consider mentioning key CNN terms: missing {miss}")
    else:
        notes.append("✅ mentions key CNN terms")

    if not contains_any(md, ["synthetic", "generate", "dataset"]):
        notes.append("⚠️ ensure you explicitly state synthetic data generation")
    else:
        notes.append("✅ mentions synthetic data generation")

    if not contains_any(md, ["ddos", "cyber", "security", "attack", "intrusion"]):
        notes.append("⚠️ ensure it clearly ties to a cybersecurity application (e.g., DDoS)")
    else:
        notes.append("✅ mentions cybersecurity context")

    return notes

def check_task2(md: str):
    notes = []
    wc = word_count_no_code(md)
    if wc < 200:
        notes.append(f"❌ word count < 200 (approx, excluding code): {wc}")
    else:
        notes.append(f"✅ word count ≥ 200 (approx, excluding code): {wc}")

    if not has_python_code(md):
        notes.append("❌ missing ```python code block")
    else:
        notes.append("✅ contains ```python code block")

    must = ["attention", "positional", "embedding", "multi-head", "transformer"]
    miss = [m for m in must if m not in md.lower()]
    if miss:
        notes.append(f"⚠️ consider mentioning key Transformer terms: missing {miss}")
    else:
        notes.append("✅ mentions key Transformer terms")

    if not contains_any(md, ["positional encoding", "position", "sin", "cos"]):
        notes.append("⚠️ make sure positional encoding is explained (and visualized)")
    else:
        notes.append("✅ mentions positional encoding")

    if not contains_any(md, ["attention", "heatmap"]):
        notes.append("⚠️ make sure attention visualization is included")
    else:
        notes.append("✅ mentions attention visualization")

    if not contains_any(md, ["synthetic", "generate", "dataset"]):
        notes.append("⚠️ ensure you explicitly state synthetic data generation")
    else:
        notes.append("✅ mentions synthetic data generation")

    if not contains_any(md, ["cyber", "security", "siem", "phishing", "malware", "ddos", "ids"]):
        notes.append("⚠️ ensure cybersecurity applications are clearly described")
    else:
        notes.append("✅ mentions cybersecurity applications")

    return notes

def check_task3(md: str):
    notes = []
    low = md.lower()

    # Must include link to provided file (exam link) AND local file mention
    if "http://max.ge/aiml_final/i_beroshvili25_91478_server.log" in low:
        notes.append("✅ includes exam log link")
    else:
        notes.append("⚠️ add the exam log link exactly as provided")

    # Must include detected intervals
    if re.search(r"\d{4}-\d{2}-\d{2}.*?-->|→", md):
        notes.append("✅ contains interval-like timestamps in report")
    else:
        notes.append("❌ missing DDoS time intervals in ddos.md")

    # Regression mention
    if "regression" in low and ("huber" in low or "linear" in low):
        notes.append("✅ describes regression baseline")
    else:
        notes.append("⚠️ ensure regression method is explained (e.g., Huber regression baseline)")

    # Repro command
    if "python task_3/ddos_regression.py" in low or "ddos_regression.py --log" in low:
        notes.append("✅ includes reproducible command")
    else:
        notes.append("⚠️ add exact command to reproduce results")

    # Visuals referenced
    imgs = find_md_images(md)
    if imgs:
        notes.append(f"✅ references {len(imgs)} image(s) in ddos.md")
    else:
        notes.append("⚠️ ddos.md should include plots as images (requests, regression fit, z-score)")

    return notes

def verify():
    ok = True

    # Required structure
    print("== Structure check ==")
    for folder, files in REQ:
        d = ROOT / folder
        if not d.exists():
            print(f"❌ missing folder: {folder}")
            ok = False
            continue
        for f in files:
            p = d / f
            if not p.exists():
                print(f"❌ missing file: {folder}/{f}")
                ok = False
            else:
                print(f"✅ found: {folder}/{f}")

    # Markdown checks + images existence
    print("\n== Markdown checks ==")
    checks = [
        ("task_1/conv_net.md", check_task1),
        ("task_2/transformer.md", check_task2),
        ("task_3/ddos.md", check_task3),
    ]

    for rel, fn in checks:
        p = ROOT / rel
        if not p.exists():
            continue
        md = read_text(p)
        print(f"\n--- {rel} ---")
        for line in fn(md):
            print(line)

        # verify images exist
        imgs = find_md_images(md)
        missing = []
        for img in imgs:
            # allow ./img.png or img.png
            img_path = (p.parent / img).resolve() if not os.path.isabs(img) else Path(img)
            if not img_path.exists():
                missing.append(img)
        if missing:
            ok = False
            print(f"❌ missing referenced image files: {missing}")
        elif imgs:
            print("✅ all referenced images exist")

    print("\n== Result ==")
    if ok:
        print("✅ Looks submission-ready. Fix any ⚠️ notes to maximize score.")
        return 0
    else:
        print("❌ Some required items are missing. Fix ❌ items before submission.")
        return 1

if __name__ == "__main__":
    sys.exit(verify())

