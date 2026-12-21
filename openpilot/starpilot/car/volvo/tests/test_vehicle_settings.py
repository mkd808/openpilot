"""The Volvo V40 parked preferences through StarPilot 7.1.0's vehicle page: rows from vehicle_feature_rows, the confirmation
from vehicle_bool and the apply dispatch in FeatureSettingsOwner, all via the vehicle_settings registry."""
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from opendbc.car.volvo.interface import CarInterface
from opendbc.car.volvo.values import CAR
from openpilot.starpilot.car.volvo import (auto_hold_settings, green_resume_settings, nvme_storage_settings, op_pullaway_settings,
                                           stop_sign_2s_settings, takeover_settings, vehicle_settings)
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question

try:  # libparams_c is built for the device; on a dev machine without it only the registry test runs
  from openpilot.common.params import Params
  from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
  from openpilot.starpilot.ui.feature_settings_state import FeaturePage, row_change
except (OSError, ImportError):  # also msgq on a dev machine
  Params = None
needs_params = pytest.mark.skipif(Params is None, reason="libparams_c / msgq not built")

FLAG_TOGGLES = [m for m in vehicle_settings.MODULES if m is not nvme_storage_settings]


def v40_params(alpha: bool):
  cp = CarInterface.get_non_essential_params(CAR.VOLVO_V40)
  return CarInterface._get_params(cp, CAR.VOLVO_V40, {0: {}, 1: {}, 2: {}}, [], alpha, False, False)


@pytest.fixture
def flags(monkeypatch, tmp_path):
  paths = {}
  for module in FLAG_TOGGLES:
    path = str(tmp_path / module.KEY)
    if hasattr(module, 'FLAGS'):  # one switch for several files (op_stops_settings)
      path = tuple(f"{path}_{i}" for i in range(len(module.FLAGS)))
      monkeypatch.setattr(module.present, '__defaults__', (path,))
    paths[module.KEY] = path
    monkeypatch.setattr(module.enabled, '__defaults__', (path,))
    monkeypatch.setattr(module.apply, '__defaults__', (path,))
    if hasattr(module, 'read_selection'):
      monkeypatch.setattr(module, 'read_selection', lambda params: SimpleNamespace(readable=True, valid=True, raw=b'v40'))
  from opendbc.car.volvo.values import CarControllerParams
  monkeypatch.setattr(CarControllerParams, 'C1_OP_TAKEOVER_FLAG', paths[takeover_settings.KEY])  # the pull-away's exclusion check
  return paths


def owner_for(tmp_path, cp):
  current = SimpleNamespace(cp=cp, parked=True)
  owner = FeatureSettingsOwner(Params(str(tmp_path / 'params')), lambda group: current.parked and group in ('vehicle', 'parked_preferences'),
                               vehicle_fingerprint=lambda: current.cp.carFingerprint, vehicle_params=lambda: current.cp)
  return owner, current


def vehicle_rows(owner, current):
  state = owner.snapshot(FeaturePage.VEHICLE, parked=current.parked, system_long=True, lateral_context=True, metric=True)
  return {row.key: row for row in state.rows if row.key in vehicle_settings.KEYS}


def test_registry_keys_and_questions():
  assert vehicle_settings.KEYS == {
    'VolvoC1ResumeAssist', 'VolvoC1PullAway', 'VolvoC1StopSign2sShadow', 'VolvoC1GreenResume', 'VolvoC1OpBraking', 'VolvoC1OpStopBraking',
    'VolvoC1OpStops', 'VolvoNvmeStorage', 'VolvoC1Takeover', 'VolvoC1CmdStop', 'VolvoC1AutoHold', 'VolvoC1PrefillB5'}
  assert vehicle_settings.KEYS <= VEHICLE_BOOL_KEYS
  for key in vehicle_settings.KEYS:
    on = confirmation_question(SimpleNamespace(key=key, value='On'))
    off = confirmation_question(SimpleNamespace(key=key, value='Off'))
    assert on.endswith(('?', '.', ':')) and off and on != off


@needs_params
def test_every_flag_toggle_round_trips_through_the_vehicle_page(flags, tmp_path):
  owner, current = owner_for(tmp_path, v40_params(alpha=True))
  rows = vehicle_rows(owner, current)
  assert {m.KEY for m in FLAG_TOGGLES} <= set(rows)
  for module in FLAG_TOGGLES:
    if module in (stop_sign_2s_settings, green_resume_settings, auto_hold_settings):  # sub-toggles of the pull-away: On needs it on
      open(flags[op_pullaway_settings.KEY], 'a').close()
    if module is takeover_settings:  # never together with the pull-away: On needs it off
      os.remove(flags[op_pullaway_settings.KEY])
    row = vehicle_rows(owner, current)[module.KEY]
    assert row.available and row.value == 'Off'
    request = row_change(row)
    assert request is not None and request.key in VEHICLE_BOOL_KEYS
    assert not owner.apply(request)  # unconfirmed
    request = replace(request, confirmation=True)
    current.parked = False
    assert not owner.apply(request)  # On only while parked
    current.parked = True
    assert owner.apply(request) and module.enabled()
    row = vehicle_rows(owner, current)[module.KEY]
    assert row.value == 'On'
    current.parked = False  # Off is allowed while driving
    assert owner.apply(replace(row_change(vehicle_rows(owner, current)[module.KEY]), confirmation=True))
    assert not module.enabled()
    current.parked = True


@needs_params
def test_no_volvo_rows_without_alpha_long_or_on_other_cars(flags, tmp_path):
  owner, current = owner_for(tmp_path, v40_params(alpha=False))
  assert not ({'VolvoC1PullAway', 'VolvoC1OpStops'} & set(vehicle_rows(owner, current)))
  from opendbc.car.toyota.interface import CarInterface as ToyotaInterface
  from opendbc.car.toyota.values import CAR as TOYOTA
  from opendbc.car import gen_empty_fingerprint
  current.cp = ToyotaInterface.get_params(TOYOTA.TOYOTA_COROLLA_TSS2, gen_empty_fingerprint(), [], False, False, False)
  assert not vehicle_rows(owner, current)
