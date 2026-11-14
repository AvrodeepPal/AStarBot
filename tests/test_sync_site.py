"""scripts.sync_site — parsing the portfolio source into data/site.json."""

import json

from rag.knowledge import normalize_entry
from rag.prompt import SCOPE_RULES, SYSTEM_IDENTITY, build_prompt
from scripts import sync_site

ASSETS_JS = """
// comment
export const coding = [
  { name: 'C', icon: 'c' },
  { name: 'C++', icon: 'cpp' }
];

export const webIdes = [
  { name: "React.js", icon: "react" }
];
"""

SKILLS_JSX = """
  const skillSections = [
    { title: "Languages:", skills: coding },
    { title: "Web & IDEs:", skills: webIdes }
  ];
"""

NAVBAR_JS = """
export const navLinks = [
  { href: "#home", label: "Home", id: "home" },
  { href: "#skills", label: "Skills", id: "skills" }
];
export const brandConfig = { alt: "logo" };
"""


def _portfolio(tmp_path):
    for rel, body in (
        (sync_site.SKILLS_ASSETS, ASSETS_JS),
        (sync_site.SKILLS_COMPONENT, SKILLS_JSX),
        (sync_site.NAVBAR_DATA, NAVBAR_JS),
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return tmp_path


def test_parses_sections_in_page_order_with_titles(tmp_path):
    rows, nav = sync_site.read_portfolio(_portfolio(tmp_path))
    assert rows == [("Languages", ["C", "C++"]), ("Web & IDEs", ["React.js"])]
    assert nav == ["Home", "Skills"]


def test_skills_entry_lists_every_tile_verbatim(tmp_path):
    rows, nav = sync_site.read_portfolio(_portfolio(tmp_path))
    skills = {e["id"]: e for e in sync_site.build_entries(rows, nav)}["site-skills"]
    assert "Languages: C, C++." in skills["text"]
    assert "Web & IDEs: React.js." in skills["text"]
    assert "3 tools" in skills["text"]


def test_coverage_report_uses_aliases_and_word_boundaries(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "projects.json").write_text(
        json.dumps({"meta": {}, "entries": [{"id": "p", "text": "Built in C with a React frontend."}]}),
        encoding="utf-8",
    )
    rows = [("Languages", ["C", "C++"]), ("Web", ["React.js"])]
    # "C" matches, "C++" must not ride on it, "React.js" matches via its alias.
    assert sync_site.uncovered_skills(rows, data) == ["C++"]


def test_committed_site_json_is_valid_knowledge():
    payload = json.loads(sync_site.SITE_FILE.read_text(encoding="utf-8"))
    ids = [normalize_entry(e, "site")["id"] for e in payload["entries"]]
    assert ids == ["site-sections", "site-skills"]


def test_prompt_knows_it_lives_on_the_site():
    assert "embedded in his portfolio website" in SYSTEM_IDENTITY
    assert "this portfolio website itself" in SCOPE_RULES
    assert "never vouch\n  for it wholesale" in build_prompt([], None, "are his skills true?")
