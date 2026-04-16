import json
import re


# ── JUNK PATTERNS TO REMOVE FROM DESCRIPTION ────────────────────────────
JUNK_PATTERNS = [
    r"^Jobs$",
    r"ENG\s*\nবাংলা",
    r"Create Account",
    r"Sign In",
    r"For Employer",
    r"^Vacancy\s*:\s*",
    r"^\s*$",
]


def is_junk(text):
    for pattern in JUNK_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def load_json_file(filepath):
    """Handle concatenated JSON arrays like [...][...] from Scrapy re-runs."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read().strip()

    # Split on ][ to handle multiple concatenated arrays
    parts = re.split(r'\]\s*\[', content)

    all_jobs = []
    for i, part in enumerate(parts):
        if not part.startswith('['):
            part = '[' + part
        if not part.endswith(']'):
            part = part + ']'
        try:
            jobs = json.loads(part)
            all_jobs.extend(jobs)
            print(f"  ✅ Chunk {i+1}: loaded {len(jobs)} jobs")
        except json.JSONDecodeError as e:
            print(f"  ⚠️  Skipping malformed chunk {i+1}: {e}")

    return all_jobs


def clean_description(desc_list):
    cleaned = []
    seen = set()
    for item in desc_list:
        item = item.strip()
        if is_junk(item):
            continue
        if len(item) < 10:
            continue
        if item.lower() in seen:
            continue
        seen.add(item.lower())
        cleaned.append(item)
    return cleaned


def clean_skills(skills_list):
    seen = set()
    cleaned = []
    for skill in skills_list:
        skill = skill.strip()
        if skill and skill.lower() not in seen:
            seen.add(skill.lower())
            cleaned.append(skill)
    return cleaned


def clean_jobs(input_file, output_file):
    print(f"\n📂 Loading: {input_file}")
    jobs = load_json_file(input_file)
    print(f"📊 Total raw jobs loaded: {len(jobs)}\n")

    cleaned_jobs = []
    empty_skipped = 0

    for job in jobs:
        job["description"] = clean_description(job.get("description", []))
        job["skills"]      = clean_skills(job.get("skills", []))

        # Skip jobs with no useful content at all
        if not job["description"] and not job["skills"]:
            empty_skipped += 1
            continue

        cleaned_jobs.append(job)

    # ── DEDUPLICATE BY URL ───────────────────────────────────────────────
    seen_urls  = set()
    unique_jobs = []
    for job in cleaned_jobs:
        url = job.get("url", "")
        if url not in seen_urls:
            seen_urls.add(url)
            unique_jobs.append(job)

    duplicates_removed = len(cleaned_jobs) - len(unique_jobs)

    # ── SAVE ─────────────────────────────────────────────────────────────
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(unique_jobs, f, ensure_ascii=False, indent=2)

    # ── SUMMARY ──────────────────────────────────────────────────────────
    print("=" * 45)
    print(f"  Raw jobs loaded        : {len(jobs)}")
    print(f"  Empty jobs skipped     : {empty_skipped}")
    print(f"  Duplicate URLs removed : {duplicates_removed}")
    print(f"  ✅ Final clean jobs    : {len(unique_jobs)}")
    print(f"  💾 Saved to            : {output_file}")
    print("=" * 45)


# ── RUN ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    clean_jobs("April13.json", "April13_final_clean.json")