from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.values import CarControllerParams
from openpilot.selfdrive.controls.lib.volvo_resume_shadow import RESUME_ASSIST_FLAG
from openpilot.starpilot.car.volvo import green_resume_settings as gr, op_pullaway_settings as pa, takeover_settings as tk, \
  vehicle_settings
from openpilot.starpilot.car.volvo.tests.test_op_pullaway_settings import Owner, v40_params
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


@dataclass
class Request:
  value: str
  capability: object
  vehicle_fingerprint: str
  expected: bytes | None = None
  confirmation: bool = True
  dependencies: tuple = ()
  key: str = gr.KEY


@pytest.fixture
def files(monkeypatch, tmp_path):
  monkeypatch.setattr(pa, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  pullaway, flag, takeover = tmp_path / 'volvo_c1_pullaway', tmp_path / 'volvo_c1_green_resume', tmp_path / 'volvo_c1_takeover'
  monkeypatch.setattr(pa.enabled, '__defaults__', (str(pullaway),))
  monkeypatch.setattr(tk.enabled, '__defaults__', (str(takeover),))
  monkeypatch.setattr(gr.enabled, '__defaults__', (str(flag),))
  monkeypatch.setattr(gr.apply, '__defaults__', (str(flag),))
  return SimpleNamespace(pullaway=pullaway, flag=flag, takeover=takeover)


def turn(o, value, expected=None):
  return gr.apply(o, Request(value, gr.capability(o), o.vehicle_fingerprint(), expected))


def test_its_own_flag_file_off_by_default():
  assert gr.FLAG == CarControllerParams.C1_GREEN_RESUME_FLAG == "/data/volvo_c1_green_resume"
  assert gr.FLAG not in (RESUME_ASSIST_FLAG, CarControllerParams.C1_SS2S_FLAG, CarControllerParams.C1_SS2S_ACTUATE_FLAG)
  assert gr.KEY in vehicle_settings.KEYS and gr.KEY in VEHICLE_BOOL_KEYS
  assert 'stop sign' in confirmation_question(SimpleNamespace(key=gr.KEY, value='On'))


def test_row_is_off_without_its_file(files):
  o = Owner(v40_params(alpha=True))
  files.pullaway.touch()
  row = gr.row(o, True, gr.capability(o))
  assert row.value == 'Off' and row.default_value == 'Off' and row.available


def test_a_sub_toggle_of_the_pull_away(files):
  o = Owner(v40_params(alpha=True))
  assert not gr.row(o, True, gr.capability(o)).available
  assert not turn(o, 'On') and not files.flag.exists()
  files.pullaway.touch()
  assert turn(o, 'On', b'0') and files.flag.exists()
  files.pullaway.unlink()
  assert gr.row(o, True, gr.capability(o)).available  # Off stays reachable
  assert turn(o, 'Off', b'1') and not files.flag.exists()


def test_on_only_while_parked_off_any_time(files):
  files.pullaway.touch()
  assert not turn(Owner(v40_params(alpha=True), parked=False), 'On')
  assert turn(Owner(v40_params(alpha=True)), 'On')
  assert turn(Owner(v40_params(alpha=True), parked=False), 'Off') and not files.flag.exists()


def test_no_row_without_alpha_long():
  assert gr.capability(Owner(v40_params(alpha=False))) is None


def test_a_sub_toggle_of_hands_off_stop_and_go_too(files):
  # handoff 0.46: at 114 (the takeover) the green light's Resume goes through OP's own hold and launch, so the row is
  # available with either mode on, and with neither it says so
  o = Owner(v40_params(alpha=True))
  row = gr.row(o, True, gr.capability(o))
  assert not row.available and 'Hands-off stop and go' in row.reason and 'Pull-away' in row.reason
  assert not turn(o, 'On') and not files.flag.exists()
  files.takeover.touch()
  assert gr.row(o, True, gr.capability(o)).available
  assert turn(o, 'On', b'0') and files.flag.exists()
  assert not turn(Owner(v40_params(alpha=True), parked=False), 'Off', b'0')  # expected mismatch still refused
  files.takeover.unlink()
  assert gr.row(o, True, gr.capability(o)).available  # Off stays reachable
  assert turn(o, 'Off', b'1') and not files.flag.exists()


def test_both_modes_never_needed_together(files):
  o = Owner(v40_params(alpha=True))
  files.takeover.touch()
  assert not pa.enabled() and turn(o, 'On')
