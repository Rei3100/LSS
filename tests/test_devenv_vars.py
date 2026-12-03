import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dev_state  # noqa: E402
import devenv_vars  # noqa: E402
import env_check  # noqa: E402
import strata_process_job  # noqa: E402


@pytest.fixture
def clean(monkeypatch):
    for name in devenv_vars.NAMES:
        monkeypatch.delenv("DEVENV_" + name, raising=False)
        monkeypatch.delenv("LSS_" + name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("names", [("DEVENV_",), ("LSS_",), ("DEVENV_", "LSS_")])
def test_new_former_and_both_names_reach_the_same_state(clean, tmp_path, names):
    state = tmp_path / "state"
    state.mkdir()
    for prefix in names:
        clean.setenv(prefix + "DEV_STATE", str(state))
    assert dev_state.dev_state_root() == state.resolve()


def test_same_path_spelled_differently_is_not_a_conflict(clean, tmp_path):
    clean.setenv("DEVENV_DEV_STATE", str(tmp_path) + os.sep)
    clean.setenv("LSS_DEV_STATE", str(tmp_path))
    assert devenv_vars.get("DEV_STATE") == str(tmp_path) + os.sep


@pytest.mark.parametrize("name", sorted(devenv_vars.protected_env.NAMES))
def test_protected_aliases_share_one_resolution_rule(name, tmp_path):
    resolver = devenv_vars.protected_env
    new, old = "DEVENV_" + name, "LSS_" + name
    if name == "GITHUB_REPOSITORY":
        value, equivalent, different = "Example/Project", "example/project", "example/other"
    else:
        value = str(tmp_path / "Synthetic")
        equivalent = (value.lower().replace(os.sep, "/") if os.name == "nt" else value) + "/./"
        different = str(tmp_path / "Different")
    for env in ({old: value}, {new: value}, {new: value, old: equivalent},
                {new: "", old: value}, {new: value, old: ""}):
        assert resolver.get(name, env) == value
    assert resolver.get(name, {new: "", old: ""}, "fallback") == "fallback"
    with pytest.raises(resolver.ConflictError) as error:
        resolver.get(name, {new: value, old: different})
    message = str(error.value)
    assert new in message and old in message and value not in message and different not in message


@pytest.mark.parametrize("name", sorted(devenv_vars.PROTECTED))
def test_protected_names_that_disagree_stop_without_showing_values(clean, tmp_path, name):
    clean.setenv("DEVENV_" + name, str(tmp_path / "new"))
    clean.setenv("LSS_" + name, str(tmp_path / "old"))
    with pytest.raises(devenv_vars.ConflictError) as raised:
        devenv_vars.get(name)
    assert name in str(raised.value) and str(tmp_path) not in str(raised.value)


def test_disagreeing_protected_state_stops_dev_state(clean, tmp_path):
    clean.setenv("DEVENV_DEV_STATE", str(tmp_path / "a"))
    clean.setenv("LSS_DEV_STATE", str(tmp_path / "b"))
    with pytest.raises(devenv_vars.ConflictError):
        dev_state.dev_state_root()


def test_disagreeing_protected_roots_list_stops(clean, tmp_path):
    clean.setenv("DEVENV_PROTECTED_STATE_ROOTS", str(tmp_path / "a"))
    clean.setenv("LSS_PROTECTED_STATE_ROOTS", os.pathsep.join([str(tmp_path / "a"), str(tmp_path / "b")]))
    with pytest.raises(devenv_vars.ConflictError):
        devenv_vars.get("PROTECTED_STATE_ROOTS")


def test_unprotected_names_prefer_the_new_name(clean):
    clean.setenv("DEVENV_STRATA_PROFILE", "coder")
    clean.setenv("LSS_STRATA_PROFILE", "general")
    assert devenv_vars.get("STRATA_PROFILE") == "coder"


def test_unknown_names_are_refused():
    with pytest.raises(KeyError):
        devenv_vars.get("PY")


def test_child_processes_receive_both_names(clean):
    env = devenv_vars.child_env({}, STRATA_PIN="pin.json")
    assert env["DEVENV_STRATA_PIN"] == env["LSS_STRATA_PIN"] == "pin.json"
    devenv_vars.pop_both(env, "STRATA_PIN")
    assert not env


def test_owned_process_job_is_passed_under_both_names(clean, monkeypatch):
    captured = {}

    def fake_popen(command, **kwargs):
        captured.update(kwargs["env"])
        raise RuntimeError("stop before starting")

    monkeypatch.setattr(strata_process_job.subprocess, "Popen", fake_popen)
    job = object.__new__(strata_process_job.OwnedProcessJob)
    job._handle, job._started, job.storage_job, job.name = 1, False, None, "job-name"
    with pytest.raises(RuntimeError, match="stop before starting"):
        job.start(["child"], env={})
    assert captured["DEVENV_OWNED_PROCESS_JOB"] == captured["LSS_OWNED_PROCESS_JOB"] == "job-name"


def test_environment_check_reads_either_name_and_fails_on_conflict(tmp_path):
    for env in ({"DEVENV_DEV_STATE": str(tmp_path)}, {"LSS_DEV_STATE": str(tmp_path)}):
        assert env_check.check(tmp_path, env)["checks"]["LSS_DEV_STATE"] == "PASS"
    conflict = {"DEVENV_DEV_STATE": str(tmp_path), "LSS_DEV_STATE": str(tmp_path / "other")}
    assert env_check.check(tmp_path, conflict)["checks"]["LSS_DEV_STATE"] == "FAIL"


def test_storage_policy_names_that_disagree_stop(clean, tmp_path):
    clean.setenv("DEVENV_STORAGE_POLICY_JSON", "{}")
    clean.setenv("LSS_STORAGE_POLICY_JSON", '{"other": 1}')
    with pytest.raises(devenv_vars.ConflictError):
        devenv_vars.get("STORAGE_POLICY_JSON")


def test_storage_reservation_child_receives_both_names(clean):
    import storage_budget

    env = storage_budget.Reservation("token", 0, [], policy={"rules": 1}).child_env()
    assert env[storage_budget.TOKEN_ENV] == env["DEVENV_STORAGE_RESERVATION"] == "token"
    assert env["LSS_STORAGE_POLICY_JSON"] == env["DEVENV_STORAGE_POLICY_JSON"] == '{"rules": 1}'


def test_resource_settings_read_either_name(clean):
    import quiet_cpu

    clean.setenv("DEVENV_QUIET_CPU_ONE_CORE_DUTY", "0.5")
    assert quiet_cpu.quiet_wall_timeout(10) == 20
    env = quiet_cpu.capped_child_env({}, units=1000, cores=2)
    assert env["DEVENV_QUIET_CPU_ONE_CORE_DUTY"] == env["LSS_QUIET_CPU_ONE_CORE_DUTY"] == "0.2"


def test_storage_job_environment_sets_and_clears_both_names(clean):
    env = strata_process_job.storage_job_environment({}, "storage-job")
    assert env["DEVENV_DEV_STORAGE_JOB"] == env["LSS_DEV_STORAGE_JOB"] == "storage-job"
    assert strata_process_job.storage_job_environment(env, None) == {}

def test_a_child_receives_an_inherited_value_under_both_names():
    env = devenv_vars.child_env({"DEVENV_PRIVATE_ROOT": "/x/p", "DEVENV_DEV_STATE": "/x/s"})
    assert env["LSS_PRIVATE_ROOT"] == env["DEVENV_PRIVATE_ROOT"] == "/x/p"
    assert env["LSS_DEV_STATE"] == "/x/s"
    old_only = devenv_vars.mirror({"LSS_WORK_ROOT": "/x/w"})
    assert old_only["DEVENV_WORK_ROOT"] == "/x/w"


def test_a_child_is_not_started_with_disagreeing_protected_names():
    with pytest.raises(devenv_vars.ConflictError):
        devenv_vars.child_env({"DEVENV_DEV_STATE": "/x/a", "LSS_DEV_STATE": "/x/b"})


def test_a_path_that_differs_only_by_spaces_is_a_conflict():
    with pytest.raises(devenv_vars.ConflictError):
        devenv_vars.get("PRIVATE_ROOT", {"DEVENV_PRIVATE_ROOT": " /x/p", "LSS_PRIVATE_ROOT": "/x/p"})


@pytest.mark.parametrize("name", ["OWNED_PROCESS_JOB", "DEVMEM_RERANK_SUPERVISED"])
def test_local_ai_trust_variables_are_protected(name):
    with pytest.raises(devenv_vars.ConflictError):
        devenv_vars.get(name, {"DEVENV_" + name: "a", "LSS_" + name: "b"})


def test_the_command_line_prints_a_value(monkeypatch, capsys):
    monkeypatch.setenv("LSS_WORK_ROOT", "/x/w")
    monkeypatch.delenv("DEVENV_WORK_ROOT", raising=False)
    assert devenv_vars.main(["WORK_ROOT"]) == 0
    assert capsys.readouterr().out.strip() == "/x/w"
    assert devenv_vars.main(["NOT_A_NAME"]) == 2


def test_storage_policy_names_are_checked_even_when_a_json_policy_is_inherited(monkeypatch):
    import storage_budget
    monkeypatch.setenv("DEVENV_STORAGE_POLICY_JSON", "{}")
    monkeypatch.setenv("LSS_STORAGE_POLICY_JSON", "{}")
    monkeypatch.setenv("DEVENV_STORAGE_POLICY", "/x/a.json")
    monkeypatch.setenv("LSS_STORAGE_POLICY", "/x/b.json")
    # storage_budget may load the module under its package name.
    with pytest.raises(storage_budget.devenv_vars.ConflictError):
        storage_budget._policy()


def test_an_explicit_policy_does_not_hide_disagreeing_inherited_names(monkeypatch, tmp_path):
    import storage_budget
    for name in ("STORAGE_POLICY", "STORAGE_RESERVATION"):
        monkeypatch.delenv("DEVENV_" + name, raising=False)
        monkeypatch.delenv("LSS_" + name, raising=False)
    monkeypatch.setenv("DEVENV_STORAGE_POLICY_JSON", '{"a": 1}')
    monkeypatch.setenv("LSS_STORAGE_POLICY_JSON", '{"a": 2}')
    assert storage_budget.main(["run", "--policy", str(tmp_path / "p.json"), "--", "cmd"]) == 2


def test_list_items_that_differ_only_by_surrounding_spaces_agree():
    value = os.pathsep.join(["/x/a", "/x/b"])
    spaced = os.pathsep.join([" /x/a ", "/x/b"])
    assert devenv_vars.get("PROTECTED_STATE_ROOTS",
                           {"DEVENV_PROTECTED_STATE_ROOTS": value, "LSS_PROTECTED_STATE_ROOTS": spaced}) == value


def test_the_command_line_prints_locations_only(capsys):
    assert devenv_vars.main(["STRATA_API_KEY"]) == 2
    assert devenv_vars.main(["OWNED_PROCESS_JOB"]) == 2


def test_an_explicit_policy_does_not_read_a_broken_inherited_policy(monkeypatch, tmp_path):
    import storage_budget
    for name in ("STORAGE_POLICY", "STORAGE_RESERVATION", "STORAGE_POLICY_JSON"):
        monkeypatch.delenv("DEVENV_" + name, raising=False)
        monkeypatch.delenv("LSS_" + name, raising=False)
    monkeypatch.setenv("LSS_STORAGE_POLICY_JSON", "not json")
    loaded = []
    monkeypatch.setattr(storage_budget, "_tiers", lambda: type("T", (), {
        "load_policy": staticmethod(lambda path: loaded.append(path) or (_ for _ in ()).throw(SystemExit(7)))})())
    with pytest.raises(SystemExit) as stop:
        storage_budget.main(["run", "--policy", str(tmp_path / "p.json"), "--", "cmd"])
    assert stop.value.code == 7 and loaded == [tmp_path / "p.json"]
