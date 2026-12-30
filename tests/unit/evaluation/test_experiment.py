"""What an experiment file may say, and what is refused before anything is trained."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from graphsentinel.evaluation.experiment import ExperimentFile
from graphsentinel.settings import SettingsError, read

FILE = """
dataset = "synthetic_events"
seeds = [0, 1]
label_delay = 1440

[[variant]]
name = "late"
detector = "event_boosting"
timing = { moment = "close", delay = 720 }

[[variant]]
name = "early"
detector = "event_boosting"

[[comparison]]
name = "waiting"
question = "does waiting help?"
variant = "late"
against = "early"
"""

AGAIN = """
[[comparison]]
name = "waiting"
question = "and not waiting?"
variant = "early"
against = "late"

[[comparison]]
"""


def written(folder: Path, text: str) -> Path:
    path = folder / "experiment.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_file_is_read_with_its_defaults(tmp_path: Path) -> None:
    file = read(written(tmp_path, FILE), ExperimentFile)
    late, early = file.variant
    assert (file.partition, file.calibration, late.timing.delay, early.refit) == (
        "validation",
        "platt",
        720,
        "once",
    )
    (asked,) = file.comparison
    assert (asked.metric, asked.expects, asked.margin, asked.family) == (
        "average_precision",
        "better",
        0,
        "main",
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"label_delay = 1440": "label_delay = 720"}, "late waits until its class is known"),
        ({"label_delay = 1440": "label_delay = 60"}, "late waits until its class is known"),
        ({'name = "early"': 'name = "early"\nlabel_delay = 0'}, None),
        ({"delay = 720 }": "delay = 720 }\nlabel_delay = 300"}, "late waits until its class is known"),
        ({'name = "early"': 'name = "late"'}, "two variants are called late"),
        ({"[[comparison]]": AGAIN}, "two comparisons are called waiting"),
        ({'against = "early"': 'against = "nobody"'}, "waiting compares nobody, which is not a variant"),
        ({'against = "early"': 'against = "late"'}, "waiting compares late with itself"),
        ({'against = "early"': 'against = "other/early"'}, None),
        ({'against = "early"': 'against = "ibm/other/early"'}, None),
        ({'against = "early"': 'against = "../../secret/early"'}, "waiting: '../../secret/early' is not"),
        ({'against = "early"': 'against = "/etc/early"'}, "waiting: '/etc/early' is not"),
        ({'against = "early"': "against = 0.1"}, None),
        ({'against = "early"': 'against = "early"\nexpects = "not_worse"'}, "waiting needs a margin"),
        ({'against = "early"': 'against = "early"\nexpects = "not_worse"\nmargin = 0.05'}, None),
        ({'question = "does waiting help?"': ""}, "comparison.0.question: Field required"),
        ({'question = "does': 'answer = "yes"\nquestion = "does'}, "answer: Extra inputs are not permitted"),
        ({"seeds = [0, 1]": "seeds = []"}, "seeds"),
        ({"seeds = [0, 1]": "seeds = [0, 0]"}, "the same seed twice"),
        ({"seeds = [0, 1]": "seeds = [-1, 0]"}, "seeds.0"),
        ({'dataset = "synthetic_events"': 'dataset = "synthetic_events"\nstrata = ["a", "a"]'}, "a twice"),
        ({"[[comparison]]": "[[comparision]]"}, "comparision: Extra inputs are not permitted"),
    ],
)
def test_what_a_file_may_not_say_is_named(
    changes: Mapping[str, str], message: str | None, tmp_path: Path
) -> None:
    text = FILE
    for old, new in changes.items():
        assert old in text
        text = text.replace(old, new)
    path = written(tmp_path, text)
    if message is None:
        assert read(path, ExperimentFile).seeds
        return
    with pytest.raises(SettingsError) as error:
        read(path, ExperimentFile)
    assert message in str(error.value)
