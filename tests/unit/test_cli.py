"""The command line finds its commands and explains what went wrong."""

import textwrap
from importlib import metadata
from pathlib import Path

import pytest

from graphsentinel import commands
from graphsentinel.cli import main


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Add one command in a folder of its own: nothing that is shared changes."""
    source = """
        from graphsentinel.errors import UserError

        HELP = "Count something."


        def configure(parser):
            parser.add_argument("--times", type=int, default=1)


        def run(options):
            if options.times == 0:
                raise UserError("zero times is not enough")
            if options.times < 0:
                raise ValueError("a fault of the program")
            return options.times
        """
    (tmp_path / "planted_count.py").write_text(textwrap.dedent(source), encoding="utf-8")
    (tmp_path / "_planted_helper.py").write_text("raise RuntimeError('this is not a command')", "utf-8")
    monkeypatch.setattr(commands, "__path__", [*commands.__path__, str(tmp_path)])


@pytest.mark.usefixtures("planted")
def test_a_new_file_is_a_new_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main(["--help"])
    assert end.value.code == 0
    listed = capsys.readouterr().out
    assert "planted_count" in listed
    assert "Count something." in listed
    assert "helper" not in listed
    assert main(["planted_count", "--times", "3"]) == 3


@pytest.mark.usefixtures("planted")
def test_what_the_user_can_fix_is_said_without_a_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["planted_count", "--times", "0"]) == 1
    assert capsys.readouterr().err == "graphsentinel: zero times is not enough\n"


@pytest.mark.usefixtures("planted")
def test_a_fault_of_the_program_is_not_hidden() -> None:
    with pytest.raises(ValueError, match="a fault of the program"):
        main(["planted_count", "--times", "-1"])


def test_it_tells_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main(["--version"])
    assert end.value.code == 0
    assert capsys.readouterr().out == f"graphsentinel {metadata.version('graphsentinel')}\n"


def test_without_a_command_it_says_how_it_is_used(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main([])
    assert end.value.code == 2
    assert "command" in capsys.readouterr().err


def test_installing_the_package_gives_the_command() -> None:
    (command,) = metadata.entry_points(group="console_scripts", name="graphsentinel")
    assert command.load() is main
