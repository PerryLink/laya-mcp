"""Pytest guards for the installer arguments and the DSH bundle template.

The bulk of this repository's checks are the three script suites in this
directory; these are the small, independent assertions that used to be implied
only by a CLI help string:

* ``--skill-name`` becomes a directory component under every harness's skill
  root, so it must not be able to traverse out of it;
* the skill directory name must match the frontmatter ``name`` the harness keys
  the skill by;
* the DSH bundle is a template and must not carry one developer's absolute paths;
* the packaged SKILL.md declares the default skill name.

Run with ``python -m pytest -q``. This imports only stdlib code from the package,
so it needs no model, torch, or network.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from laya_mcp.harnesses import (  # noqa: E402 - sys.path is set above
    DEFAULT_SKILL_NAME,
    _frontmatter_name,
    install,
    validate_skill_name,
)

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["laya", "laya-mcp", "team.one", "a_b", "A1"])
def test_portable_skill_names_are_accepted(name: str) -> None:
    assert validate_skill_name(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "../escaped",
        "../../escaped",
        "a/b",
        "a\\b",
        "with space",
        "/absolute",
        ".hidden",
        "a\nb",
    ],
)
def test_traversal_and_non_components_are_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        validate_skill_name(name)


def test_frontmatter_name_is_read_and_unquoted() -> None:
    assert _frontmatter_name("---\nname: custom\n---\nbody\n") == "custom"
    assert _frontmatter_name('---\nname: "laya"\n---\n') == "laya"
    assert _frontmatter_name("no frontmatter") is None
    assert _frontmatter_name("---\ndescription: x\n---\n") is None


def test_packaged_skill_declares_the_default_name() -> None:
    content = (REPO / "src" / "laya_mcp" / "SKILL.md").read_text(encoding="utf-8")
    assert _frontmatter_name(content) == DEFAULT_SKILL_NAME


def test_install_refuses_traversal_without_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    cursor_config = tmp_path / ".cursor" / "mcp.json"
    cursor_config.parent.mkdir(parents=True)
    cursor_config.write_text('{"mcpServers": {}}', encoding="utf-8")

    code = install(harness="cursor", skill_only=True, skill_name="../../escaped")

    assert code == 2
    escaped = tmp_path / "escaped" / "SKILL.md"
    assert not escaped.exists()
    assert not (tmp_path.parent / "escaped" / "SKILL.md").exists()


def test_install_refuses_frontmatter_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    source = tmp_path / "other.md"
    source.write_text("---\nname: other\n---\nbody\n", encoding="utf-8")
    cursor_config = tmp_path / ".cursor" / "mcp.json"
    cursor_config.parent.mkdir(parents=True)
    cursor_config.write_text('{"mcpServers": {}}', encoding="utf-8")

    code = install(
        harness="cursor",
        skill_only=True,
        skill_name="laya",
        skill_source=str(source),
    )

    assert code == 2
    assert not (tmp_path / ".cursor" / "skills" / "laya" / "SKILL.md").exists()


def test_dsh_bundle_is_a_template_without_developer_paths() -> None:
    bundle = REPO / "dsh-mcp-bundle"
    patch = (bundle / "cordis.patch.yml").read_text(encoding="utf-8")

    assert "D:\\Projects" not in patch
    assert "C:\\Users\\" not in patch
    assert "<absolute path to the Python that can import laya_mcp>" in patch
    assert "<absolute path to the local Laya model snapshot>" in patch
    assert (bundle / "README.md").is_file()
