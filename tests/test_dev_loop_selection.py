from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED = (".agents/skills/dev-loop/SKILL.md", ".claude/skills/dev-loop/SKILL.md",
          ".agents/skills/local-draft/SKILL.md", ".claude/skills/local-draft/SKILL.md")
PRODUCT_WORDS = ("audio", "Tauri", "episode", "BGM", "extraction", "Product ")


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def test_dev_loop_has_one_selection_order():
    skill = read(".agents/skills/dev-loop/SKILL.md")
    choose = next(line for line in skill.splitlines() if line.startswith("2. **Choose**:"))
    tiers = ("explicit owner request", "development environment", "product foundation", "individual features")
    positions = [choose.index(tier) for tier in tiers]
    assert positions == sorted(positions)
    assert "within that tier" in choose
    assert "Work in this order" not in skill


def test_shared_skills_hold_no_product_meaning():
    for path in SHARED:
        text = read(path)
        found = [word for word in PRODUCT_WORDS if word in text]
        assert not found, f"{path}: {found}"


def test_dev_loop_defines_the_progress_record_and_subagent_condition():
    skill = read(".agents/skills/dev-loop/SKILL.md")
    assert "## Progress record" in skill
    for part in ("**Current state**", "**Next**", "**Waiting on the owner**", "**Stages**"):
        assert part in skill
    assert "only when Codex is exhausted and Claude would clearly be left over" in skill


def test_former_skill_name_points_to_the_renamed_skill():
    for side, target in ((".agents", "../local-draft/SKILL.md"), (".claude", ".agents/skills/local-draft/SKILL.md")):
        pointer = read(f"{side}/skills/lss-local-draft/SKILL.md")
        assert "name: lss-local-draft" in pointer and target in pointer
        assert "name: local-draft" in read(f"{side}/skills/local-draft/SKILL.md")