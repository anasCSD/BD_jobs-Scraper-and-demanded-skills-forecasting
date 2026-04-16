import json
import csv
import os
from collections import Counter
from datetime import datetime

# ── LOAD DATA ────────────────────────────────────────────────────────────
with open("bdjobs_final_clean.json", "r", encoding="utf-8") as f:
    jobs = json.load(f)

os.makedirs("output", exist_ok=True)

# ── COUNT SKILLS ─────────────────────────────────────────────────────────
all_skills = []
for job in jobs:
    for skill in job.get("skills", []):
        skill = skill.strip()
        if skill:
            all_skills.append(skill.lower())

skill_counts = Counter(all_skills)

# ── SAVE TO CSV ───────────────────────────────────────────────────────────
with open("output/skill_counts.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["skill", "count", "date"])
    today = datetime.today().strftime("%Y-%m-%d")
    for skill, count in skill_counts.most_common():
        writer.writerow([skill, count, today])

print(f"✅ Total unique skills found : {len(skill_counts)}")
print(f"✅ Top 20 in-demand skills   :")
for skill, count in skill_counts.most_common(20):
    bar = "█" * count
    print(f"  {skill:<40} {count:>3}  {bar}")