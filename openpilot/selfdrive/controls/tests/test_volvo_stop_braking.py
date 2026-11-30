from types import SimpleNamespace

from openpilot.selfdrive.controls.lib import volvo_stop_braking as sb


def test_cem_stop_or_force_stop_episode():
  assert sb.stop_braking_requested(True, True, 'cem_stop', False, 0)
  assert sb.stop_braking_requested(False, False, '', True, 123)
  assert not sb.stop_braking_requested(True, True, 'curve', False, 0)  # experimental for another reason
  assert not sb.stop_braking_requested(True, False, 'cem_stop', False, 0)  # not (or no longer) experimental
  assert not sb.stop_braking_requested(False, True, 'cem_stop', False, 0)  # stale
  assert not sb.stop_braking_requested(False, False, '', False, 123)  # stale episode
  assert not sb.stop_braking_requested(True, False, '', True, 0)


class SM(dict):
  def __init__(self, now, ages, cem, episode):
    super().__init__(slcState=SimpleNamespace(conditionalMode=cem),
                     starpilotLongitudinalPlan=SimpleNamespace(forceStopEpisodeMonoTime=episode))
    self.seen = dict.fromkeys(self, True)
    self.valid = dict.fromkeys(self, True)
    self.logMonoTime = {k: now - ages.get(k, 0) for k in self}


def test_from_sm_freshness():
  now = 10_000_000_000
  cem = SimpleNamespace(experimental=True, reason='cem_stop')
  assert sb.from_sm(SM(now, {}, cem, 0), now)
  assert not sb.from_sm(SM(now, {'slcState': sb.FRESH_NS + 1}, cem, 0), now)
  idle = SimpleNamespace(experimental=False, reason='no_trigger')
  assert sb.from_sm(SM(now, {}, idle, 5), now)
  assert not sb.from_sm(SM(now, {'starpilotLongitudinalPlan': sb.FRESH_NS + 1}, idle, 5), now)
  assert not sb.from_sm({}, now)  # nothing to read: never brakes
