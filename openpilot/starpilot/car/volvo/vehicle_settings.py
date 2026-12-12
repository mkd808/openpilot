"""Volvo V40 parked preferences on the vehicle settings page: one registry for the rows, the apply dispatch and the
confirmation questions, so the shared StarPilot UI files only need one hook each (vehicle_feature_rows.vehicle_rows,
FeatureSettingsOwner._apply and vehicle_bool)."""

from openpilot.starpilot.car.volvo import (
  nvme_storage_settings,
  op_braking_settings,
  op_cmd_stop_settings,
  op_deepen_settings,
  op_early_cancel_settings,
  op_fullstop_hold_settings,
  op_fullstop_settings,
  op_stop_braking_settings,
  op_pullaway_p2_settings,
  op_pullaway_p3_settings,
  op_pullaway_settings,
  op_takeover_settings,
  resume_assist_settings,
)

# Display order on the vehicle page
MODULES = (
  resume_assist_settings,
  op_braking_settings,
  op_stop_braking_settings,
  op_deepen_settings,
  op_fullstop_settings,
  op_takeover_settings,
  op_pullaway_settings,
  op_pullaway_p2_settings,
  op_pullaway_p3_settings,
  op_fullstop_hold_settings,
  op_cmd_stop_settings,
  op_early_cancel_settings,
  nvme_storage_settings,
)
BY_KEY = {module.KEY: module for module in MODULES}
KEYS = frozenset(BY_KEY)

# (On question, Off question)
QUESTIONS = {
  resume_assist_settings.KEY: (
    "Turn on Volvo V40 Resume Assist? StarPilot will press Resume for stock ACC when the lead pulls away from a standstill.",
    "Turn off Volvo V40 Resume Assist? You will press Resume yourself after a stock ACC stop."),
  op_braking_settings.KEY: (
    "Turn on Volvo V40 OP braking (alpha)? Behind a lead above 20 km/h StarPilot may brake itself down to about -1.5 m/s^2; " +
    "stock ACC still does firmer braking and stops. Stock ACC may switch off if the car objects.",
    "Turn off Volvo V40 OP braking? StarPilot goes back to coasting only; stock ACC does all braking."),
  op_stop_braking_settings.KEY: (
    "Turn on Volvo V40 OP braking for stops (test)? When StarPilot slows for a stop sign or a red light it " +
    "may brake itself above 15 km/h, then cancels stock ACC with an alert so you finish the stop.",
    "Turn off Volvo V40 OP braking for stops? StarPilot only coasts toward stops again."),
  op_deepen_settings.KEY: (
    "Turn on Volvo V40 'OP brakes harder than ACC' (test)? While stock ACC brakes, OP may brake harder when it " +
    "needs to, never softer. Always be ready to brake.",
    "Turn off 'OP brakes harder than ACC'? Stock ACC's braking goes through unchanged again."),
  op_fullstop_settings.KEY: (
    "Turn on Volvo V40 'OP full stop' (test)? At a stop with no car ahead OP stops and holds the car; press " +
    "the gas to go. Always be ready to brake.",
    "Turn off 'OP full stop'? Stops are handed back to you at walking pace again."),
  op_takeover_settings.KEY: (
    "Turn on Volvo V40 ACC takeover (test)? OP holds the camera in standby and owns ACC for the WHOLE drive, so " +
    "Automatic Emergency Braking is OFF the entire drive. Test only in a quiet spot, foot ready. Takes effect next drive.",
    "Turn off Volvo V40 ACC takeover? Stock ACC and Automatic Emergency Braking run normally again."),
  op_pullaway_settings.KEY: (
    "Turn on the Volvo V40 pull-away test? In a stock ACC hold with no car ahead your Resume press releases the brake " +
    "hold; it starts at stage P1 (release only, brake as soon as the car creeps). Takes effect next drive. Quiet spot only.",
    "Turn off the pull-away test? Resume in a hold with no car ahead does nothing again, as in stock."),
  op_pullaway_p2_settings.KEY: (
    "Turn on pull-away stage P2 (test)? With the pull-away test on, after the hold releases OP accelerates gently up to " +
    "5 km/h, then hands back. Brake as soon as it hands back. Quiet spot only, foot over the brake.",
    "Turn off pull-away stage P2? The stage falls back to P3 if that is on, else to the stage file (P1 by default)."),
  op_pullaway_p3_settings.KEY: (
    "Turn on pull-away stage P3 (test)? With the pull-away test on, after the hold releases OP accelerates gently up to " +
    "15 km/h (wins over P2), then hands back. Brake as soon as it hands back. Quiet spot only, foot over the brake.",
    "Turn off pull-away stage P3? The stage falls back to P2 if that is on, else to the stage file (P1 by default)."),
  op_fullstop_hold_settings.KEY: (
    "Turn on Volvo V40 'OP full stop HOLD' (test)? At a bare stop OP holds the car hands-free while keeping the " +
    "camera (AEB) active the whole approach - only the standstill is bridged, City Safety stays on. Press the gas to go.",
    "Turn off 'OP full stop HOLD'? Bare stops are handed back to you at the standstill again."),
  op_cmd_stop_settings.KEY: (
    "Turn on Volvo V40 'Commanded stop' (test)? Double-tapping the LKA button at 30-45 km/h with no car ahead " +
    "makes OP brake to a stop and HOLD hands-free, independent of the planner. City Safety stays on. Foot ready.",
    "Turn off 'Commanded stop'? The LKA double-tap no longer commands a stop."),
  op_early_cancel_settings.KEY: (
    "Turn on Volvo V40 'Early ECM Cancel' (test)? 0.3 s after OP's own stop latches the hold, OP presses Cancel so " +
    "the ECM hands ACC back cleanly (skipped if your brake light is on). The brake hold lets go right after: keep your foot on the brake.",
    "Turn off 'Early ECM Cancel'? OP's holds no longer press Cancel after the latch."),
  nvme_storage_settings.KEY: (
    "Record drives to the NVMe drive after the next reboot? If openpilot then reports loggerd not running " +
    "or won't engage right after going onroad, turn this off again.",
    "Record drives to internal storage after the next reboot? Drives on the NVMe drive stay on it."),
}


def rows(owner, parked: bool) -> list:
  out = []
  for module in MODULES:
    cap = module.capability(owner)
    if cap is not None:
      out.append(module.row(owner, parked, cap))
  return out


def apply(owner, request) -> bool:
  module = BY_KEY.get(request.key)
  return module is not None and module.apply(owner, request)


def confirmation_question(request) -> str:
  on, off = QUESTIONS[request.key]
  return on if request.value == "On" else off
