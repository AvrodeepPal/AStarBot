"""Mirror what the portfolio website displays into data/site.json.

    python -m scripts.sync_site                      # regenerate from ../portfolio
    python -m scripts.sync_site --portfolio PATH     # portfolio checkout elsewhere
    python -m scripts.sync_site --check              # exit 1 if site.json is stale

The bot answers from data/*.json only, so anything the site shows that isn't
written there is invisible to it. Visitors still ask about it ("are the skills
in the skills section true?"). Most sections already mirror the knowledge base;
the Skills grid and the section list do not, so this script reads them straight
from the portfolio source, and the bot can say exactly what the page lists
instead of guessing.

It also prints which listed skills nothing else in data/ mentions. Those are
the ones the bot can only say are listed, without any detail on how he used
them; filling them in is a writing job, not something to generate.

After regenerating, run `make embed` so the new entries reach Pinecone.
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SITE_FILE = DATA_DIR / "site.json"
DEFAULT_PORTFOLIO = REPO_ROOT.parent / "portfolio"

SKILLS_ASSETS = "app/assets/skills/assets.js"
SKILLS_COMPONENT = "app/components/skills/Skills.jsx"
NAVBAR_DATA = "app/assets/data/navbarData.js"
SITE_URL = "https://avrodeeppal-portfolio.vercel.app"

# Display name -> extra spellings to look for when checking knowledge coverage.
COVERAGE_ALIASES = {
    "React.js": ["react"],
    "Next.js": ["nextjs", "next.js"],
    "Tailwind CSS": ["tailwind"],
    "Hugging Face": ["huggingface", "hugging face"],
    "Node.js": ["node", "nodejs"],
    "scikit-learn": ["sklearn", "scikit-learn"],
    "PostgreSQL": ["postgres", "postgresql"],
    "VS Code": ["vscode", "vs code"],
}

_STRING = r"""["']([^"']+)["']"""


def parse_skill_groups(assets_js: str) -> dict[str, list[str]]:
    """`export const coding = [{ name: 'C', ... }, ...]` -> {"coding": ["C", ...]}."""
    groups: dict[str, list[str]] = {}
    for var, body in re.findall(r"export const (\w+)\s*=\s*\[(.*?)\];", assets_js, re.S):
        names = re.findall(r"name:\s*" + _STRING, body)
        if names:
            groups[var] = names
    return groups


def parse_skill_sections(skills_jsx: str) -> list[tuple[str, str]]:
    """`{ title: "Languages:", skills: coding }` -> [("Languages", "coding"), ...] in page order."""
    pairs = re.findall(r"title:\s*" + _STRING + r"\s*,\s*skills:\s*(\w+)", skills_jsx)
    return [(title.rstrip(": ").strip(), var) for title, var in pairs]


def parse_nav_labels(navbar_js: str) -> list[str]:
    block = re.search(r"export const navLinks\s*=\s*\[(.*?)\];", navbar_js, re.S)
    return re.findall(r"label:\s*" + _STRING, block.group(1)) if block else []


def read_portfolio(portfolio: Path) -> tuple[list[tuple[str, list[str]]], list[str]]:
    groups = parse_skill_groups((portfolio / SKILLS_ASSETS).read_text(encoding="utf-8"))
    sections = parse_skill_sections((portfolio / SKILLS_COMPONENT).read_text(encoding="utf-8"))
    nav = parse_nav_labels((portfolio / NAVBAR_DATA).read_text(encoding="utf-8"))

    missing = [var for _, var in sections if var not in groups]
    if not sections or missing:
        raise RuntimeError(f"Could not resolve skill sections from the portfolio source (missing: {missing})")
    if not nav:
        raise RuntimeError(f"Could not read navLinks from {NAVBAR_DATA}")
    return [(title, groups[var]) for title, var in sections], nav


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def build_entries(skill_rows: list[tuple[str, list[str]]], nav: list[str]) -> list[dict]:
    rows = "\n".join(f"{title}: {', '.join(names)}." for title, names in skill_rows)
    total = sum(len(names) for _, names in skill_rows)

    sections_entry = {
        "id": "site-sections",
        "title": "This portfolio website",
        "text": (
            f"This chat sits inside my portfolio website, in the bottom-right corner. The page has these "
            f"sections, in order: {_join(nav)}. Home is the introduction, Experience is my work at "
            f"GenAIus, Skills is a grid of the tools I work with, Projects links my repositories, About "
            f"covers my background and education, and Contact has a form to message me directly."
        ),
        "links": [SITE_URL],
        "tags": ["website", "portfolio site", "this site", "page", "sections", "layout", "navigation"],
        "aliases": [
            "what is on this website",
            "what sections does the site have",
            "where can I find his projects on the page",
            "tell me about this portfolio site",
        ],
        "priority": 3,
    }

    skills_entry = {
        "id": "site-skills",
        "title": "The Skills section of this website",
        "text": (
            f"The Skills section of my portfolio, titled \"Technical Toolbox\", shows {total} tools as "
            f"icon tiles in {len(skill_rows)} rows:\n{rows}\n"
            f"The grid shows names only, with no levels or years. How I have actually used each one is "
            f"in my experience, projects and skills write-ups."
        ),
        "links": [f"{SITE_URL}/#skills"],
        "tags": ["skills section", "technical toolbox", "website", "skills", "tools", "tech stack", "icons"],
        "aliases": [
            "are the skills in the skills section true",
            "are all his skills real",
            "is the skills section accurate",
            "what skills are listed on the website",
            "what is in the technical toolbox",
            "does the site match his real skills",
            "can he really use everything listed",
        ],
        "priority": 5,
    }
    return [sections_entry, skills_entry]


def uncovered_skills(skill_rows: list[tuple[str, list[str]]], data_dir: Path) -> list[str]:
    """Listed skills that no other data/*.json entry mentions in its text or tags."""
    corpus: list[str] = []
    for path in sorted(data_dir.glob("*.json")):
        if path.name == SITE_FILE.name:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload.get("entries", []) if isinstance(payload, dict) else payload
        for e in entries:
            corpus.append((e.get("text", "") + " " + " ".join(e.get("tags", []))).lower())
    blob = "\n".join(corpus)

    missing = []
    for _, names in skill_rows:
        for name in names:
            spellings = [name.lower(), *COVERAGE_ALIASES.get(name, [])]
            if not any(re.search(r"(?<![\w+#.])" + re.escape(s) + r"(?![\w+#])", blob) for s in spellings):
                missing.append(name)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_PORTFOLIO, help="portfolio repo checkout")
    parser.add_argument("--check", action="store_true", help="exit 1 if data/site.json is out of date")
    args = parser.parse_args()

    skill_rows, nav = read_portfolio(args.portfolio)
    entries = build_entries(skill_rows, nav)

    current = json.loads(SITE_FILE.read_text(encoding="utf-8")) if SITE_FILE.exists() else None
    up_to_date = current is not None and current.get("entries") == entries

    if args.check:
        stale = "data/site.json is STALE: run `make sync-site`."
        print("data/site.json is up to date." if up_to_date else stale)
        return 0 if up_to_date else 1

    if up_to_date:
        print("data/site.json already matches the portfolio; nothing written.")
    else:
        payload = {
            "meta": {
                "source": "site",
                "description": "What the portfolio website itself shows. Generated by scripts/sync_site.py; "
                "do not edit by hand.",
                "owner": "Avrodeep Pal",
                "generated_from": [SKILLS_ASSETS, SKILLS_COMPONENT, NAVBAR_DATA],
            },
            "entries": entries,
        }
        SITE_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {SITE_FILE.relative_to(REPO_ROOT)} ({len(entries)} entries). Run `make embed` next.")

    missing = uncovered_skills(skill_rows, DATA_DIR)
    if missing:
        print(f"\nListed on the site but not described anywhere in data/ ({len(missing)}):")
        print("  " + ", ".join(missing))
        print("The bot can confirm these are listed, but has nothing on how he used them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
