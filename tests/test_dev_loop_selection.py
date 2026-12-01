from pathlib import Path


def test_dev_loop_has_one_selection_order():
    skill = (Path(__file__).resolve().parents[1] / ".agents/skills/dev-loop/SKILL.md").read_text(encoding="utf-8")
    choose = next(line for line in skill.splitlines() if line.startswith("2. **Choose**:"))
    tiers = ("explicit owner request", "development environment", "product foundation", "individual features")
    positions = [choose.index(tier) for tier in tiers]
    assert positions == sorted(positions)
    assert "within that tier" in choose
    assert "Work in this order" not in skill
