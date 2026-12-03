"""Check publication rules against a disposable copy of the tracked product."""
from collections import Counter
import hashlib
import json
import subprocess
import sys

from gate_support import GUARD, ROOT, RepoTest


class PlantedPublicGuardTests(RepoTest):
    def setUp(self):
        super().setUp()
        self.env["GIT_ALLOW_PROTOCOL"] = ""
        # The small base fixture has a VERSION file even if this product does not.
        (self.repo / "VERSION").unlink()
        tracked = self.git("ls-files", "-z", repo=ROOT).stdout.decode("utf-8").split("\0")[:-1]
        for path in tracked:
            self.write(path, (ROOT / path).read_bytes())
        self.tracked_count = len(tracked)
        self.policy = json.loads((self.repo / ".publish-allow.json").read_bytes())
        self.literal = "synthetic-t7-" + "denyword-z946"
        self.deny.write_text(f"word:{self.literal}\n", encoding="utf-8")

    def append(self, path, data):
        target = self.repo / path
        target.write_bytes(target.read_bytes() + data)

    def assert_verdict(self, proc, result, expected, returncode=1):
        self.assertEqual(proc.returncode, returncode, result)
        self.assertEqual(result["result"], {0: "PASS", 1: "BLOCK", 2: "ERROR"}[returncode])
        self.assertEqual(Counter((f["rule"], f["path"]) for f in result["findings"]),
                         Counter(expected), result)
        self.assertEqual(result["counts"], dict(Counter(rule for rule, _ in expected)))
        self.assertTrue(all(f["match"] == "<masked>" for f in result["findings"]))

    def test_working_tree_plants(self):
        proc, result = self.guard()
        self.assert_verdict(proc, result, [], returncode=0)
        self.assertEqual(result["files_checked"], self.tracked_count)

        rust = "crates/an-core/src/lib.rs"
        react = "apps/desktop/src/App.tsx"
        python = "workers/separation/scripts/fetch_vendor.py"
        private_path = "Q:" + "/synthetic-fixture/fake-library"
        self.append(rust, ("\n// -----BEGIN " + "PRIVATE KEY-----\n// gh" + "p_" + "X" * 32
                           + "\n// " + private_path + "\n").encode())
        # Keep the fixtures on the same lines in both the UTF-8 and Latin-1 scans.
        react_prefix = ("// " + self.literal.upper() + "\n// LSS-" + "CANARY-DEMO1234\n").encode()
        self.write(react, react_prefix + (self.repo / react).read_bytes())
        self.append(python, ("\n# Cookie" + ": fixture=pretend-value\n# client_" + "secret = "
                             + "X" * 24 + "\n").encode())

        named = f"tests/gates/{self.literal}.py"
        self.write(named, b"# Synthetic filename fixture\n")
        masked_name = "<masked-path:" + hashlib.sha256(named.encode()).hexdigest()[:16] + ">"

        icon = "apps/desktop/src-tauri/icons/icon.ico"
        self.assertIn(icon, self.policy["approved_paths"])
        tagged = (self.repo / icon).read_bytes() + b"\0" + self.literal.encode() + b"\0"
        self.pin(icon, tagged)

        stale = "workers/separation/vendor/msst/inference.py"
        self.assertIn(stale, self.policy["approved_paths"])
        self.append(stale, b"\n# Synthetic modification after approval\n")

        oversize = "tests/gates/synthetic-oversize.txt"
        media_extension = "tests/gates/synthetic-media.wav"
        media_signature = "tests/gates/synthetic-disguised-media.txt"
        generated = ".state/synthetic-generated.txt"
        build_log = "apps/desktop/synthetic-build.log"
        unapproved = "tests/gates/synthetic-unapproved.py"
        self.write(oversize, b"X" * (self.policy["max_blob_bytes"] + 1))
        self.admit_code(media_extension, b"Synthetic extension fixture\n")
        self.admit_code(media_signature, b"fLaC synthetic signature without audio\n")
        for path in (generated, build_log, unapproved):
            self.write(path, b"Synthetic path fixture\n")
        proc, result = self.guard()
        self.assert_verdict(proc, result, [
            ("PRIVATE_KEY", rust), ("TOKEN", rust), ("PRIVATE_PATH", rust),
            ("DENYLIST", react), ("CANARY", react), ("COOKIE", python), ("ENV_SECRET", python),
            ("DENYLIST", masked_name), ("UNAPPROVED_PATH", masked_name), ("DENYLIST", icon),
            ("OID_MISMATCH", stale), ("OVERSIZE", oversize),
            ("BINARY_OR_MEDIA", media_extension), ("BINARY_OR_MEDIA", media_signature),
            ("DENIED_PATH", generated), ("DENIED_PATH", build_log), ("UNAPPROVED_PATH", unapproved),
        ])
        self.assertEqual(next(f["line"] for f in result["findings"]
                              if f["rule"] == "DENYLIST" and f["path"] == masked_name), 0)

    def test_git_object_and_ref_plants(self):
        # Make objects only in the disposable repository, without updating a ref.
        self.git("add", "--", ".")
        tree = self.git("write-tree").stdout.decode().strip()
        clean = self.git("commit-tree", tree, "-m", "Synthetic clean subject").stdout.decode().strip()
        proc, result = self.guard("--tree-ish", clean)
        self.assert_verdict(proc, result, [], returncode=0)
        self.assertEqual(result["files_checked"], self.tracked_count)

        planted = self.git("commit-tree", tree, "-m", "Synthetic clean subject", "-m",
                           self.literal).stdout.decode().strip()
        proc, result = self.guard("--tree-ish", planted)
        self.assert_verdict(proc, result, [("DENYLIST", "<commit-metadata>")])

        # Git tree objects can represent names that cannot coexist on Windows.
        blob = self.git("rev-parse", tree + ":.publish-allow.json").stdout.decode().strip()
        root_entries = self.git("ls-tree", "-z", tree).stdout
        extras = [f"100644 blob {blob}\t{path}\0" for path in
                  ("synthetic:invalid.txt", "Synthetic-case.txt", "synthetic-case.txt")]
        extras.append(f"160000 commit {clean}\tsynthetic-gitlink\0")
        proc = subprocess.run(["git", "-C", str(self.repo), "mktree", "-z"],
                              input=root_entries + "".join(extras).encode(), capture_output=True,
                              env=self.env, check=True)
        proc, result = self.guard("--tree-ish", proc.stdout.decode().strip())
        self.assert_verdict(proc, result, [
            ("INVALID_PATH", "synthetic:invalid.txt"), ("PATH_COLLISION", "synthetic-case.txt"),
            ("UNAPPROVED_PATH", "Synthetic-case.txt"), ("UNAPPROVED_PATH", "synthetic-case.txt"),
            ("LINK_OR_SUBMODULE", "synthetic-gitlink"),
        ])

        zero = "0" * len(clean)
        main = f"HEAD {clean} refs/heads/main {zero}\n"
        agent = f"HEAD {clean} refs/heads/codex/synthetic {zero}\n"
        for update, accepted in ((main, True), (agent, True),
                                 (main.replace("refs/heads/main", "refs/tags/synthetic"), False),
                                 (main.replace("refs/heads/main", "refs/heads/feature/synthetic"), False),
                                 (f"(delete) {zero} refs/heads/main {clean}\n", False),
                                 (main + agent, False)):
            with self.subTest(update=update):
                proc = subprocess.run([sys.executable, "-I", "-B", str(GUARD), "--repo", str(self.repo),
                                       "--pre-push"], input=update.encode(), env=self.env, capture_output=True)
                expected = [] if accepted else [("PUSH_INPUT_ERROR", "<push>")]
                self.assert_verdict(proc, json.loads(proc.stdout), expected, returncode=0 if accepted else 2)

        proc, result = self.guard("--denylist", str(self.base / "synthetic-missing-denylist.txt"))
        self.assert_verdict(proc, result, [("SCAN_ERROR", "<scan>")], returncode=2)
