import json
from pathlib import Path
import subprocess
import sys


def test_reports_missing_shipped_dependency(tmp_path):
    root = tmp_path
    frontend = root / "apps/desktop"
    installed = frontend / "node_modules/example-react"
    installed.mkdir(parents=True)
    (installed / "package.json").write_text(
        json.dumps({"name": "example-react", "version": "1.2.3", "license": "MIT"}),
        encoding="utf-8",
    )
    (installed / "LICENSE").write_text("fixture licence", encoding="utf-8")
    (frontend / "package-lock.json").write_text(json.dumps({"packages": {
        "": {"name": "frontend"},
        "node_modules/example-react": {"version": "1.2.3", "resolved": "https://example.invalid/react"},
        "node_modules/dev-tool": {"version": "4.5.6", "dev": True},
    }}), encoding="utf-8")
    notices = root / "THIRD_PARTY_NOTICES.md"
    notices.write_text(
        "## npm production packages\n| `example-react` | `1.2.2` | MIT |\n", encoding="utf-8"
    )
    script = Path(__file__).resolve().parents[1] / "scripts/third_party_inventory.py"
    command = [sys.executable, "-B", str(script), "--root", str(root),
               "--cargo-registry", str(root / "unused-registry")]
    result = json.loads(subprocess.check_output(command))
    assert result["inventory"] == result["missing_notices"] == [{
        "ecosystem": "npm", "name": "example-react", "version": "1.2.3",
        "source": "https://example.invalid/react", "licence_expression": "MIT",
        "notice_required": True, "notice_files": [(installed / "LICENSE").as_posix()],
        "scope": "desktop-production",
    }]
    with notices.open("a", encoding="utf-8") as stream:
        stream.write("| `example-react` | `1.2.3` | MIT |\n")
    assert json.loads(subprocess.check_output(command))["missing_notices"] == []
