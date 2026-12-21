"""Volvo V40 parked preferences on the vehicle settings page: one registry for the rows, the apply dispatch and the
confirmation questions, so the shared StarPilot UI files only need one hook each (vehicle_feature_rows.vehicle_rows,
FeatureSettingsOwner._apply and vehicle_bool)."""

from openpilot.starpilot.car.volvo import (
  auto_hold_settings,
  green_resume_settings,
  nvme_storage_settings,
  op_braking_settings,
  op_cmd_stop_settings,
  op_pullaway_settings,
  op_stop_braking_settings,
  op_stops_settings,
  prefill_b5_settings,
  resume_assist_settings,
  stop_sign_2s_settings,
  takeover_settings,
)

# Display order on the vehicle page: stop and go first (a car ahead, then none), then braking and stops
MODULES = (
  resume_assist_settings,
  op_pullaway_settings,
  stop_sign_2s_settings,
  green_resume_settings,
  takeover_settings,
  auto_hold_settings,
  op_braking_settings,
  op_stop_braking_settings,
  op_stops_settings,
  op_cmd_stop_settings,
  prefill_b5_settings,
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
  op_pullaway_settings.KEY: (
    "Turn on Volvo V40 pull-away? In a stock ACC hold with no car ahead your Resume press releases the brake hold and " +
    "the car pulls away; stock ACC takes over at about 4 km/h and accelerates to your set speed. Takes effect next drive.",
    "Turn off pull-away? Resume in a hold with no car ahead does nothing again, as in stock. Takes effect next drive."),
  stop_sign_2s_settings.KEY: (
    "Turn on the stop-sign 2 s auto-resume shadow? At a stop sign, after the hold latches, StarPilot only LOGS whether it " +
    "would pull away 2 s later and what would stop it. Nothing is sent to the car.",
    "Turn off the stop-sign 2 s auto-resume shadow? It stops logging."),
  green_resume_settings.KEY: (
    "Turn on Volvo V40 green-light Resume (alpha)? Stopped with no car ahead StarPilot presses Resume when it sees the " +
    "light turn green, and the car pulls away (hands-off stop and go or the pull-away). Never at stop signs. Keep watching " +
    "and be ready to brake.",
    "Turn off green-light Resume? You press Resume yourself at green lights again."),
  auto_hold_settings.KEY: (
    "Turn on Volvo V40 Auto Brake Hold (alpha)? Stopped in D with ACC on and your foot on the brake, StarPilot presses Set " +
    "for you so the car's brake hold holds you. Press the gas or tap the brake to leave it; it comes back only after the " +
    "car has moved. Always be ready to brake.",
    "Turn off Auto Brake Hold? You press Set yourself at a stop again."),
  op_stops_settings.KEY: (
    "Turn on Volvo V40 'OP stops and holds'? At a stop with no car ahead OP stops and holds the car with City " +
    "Safety on, then presses Cancel so ACC can be set again: the hold lets go, keep your foot on the brake. OP may also " +
    "brake harder than stock ACC. Always be ready to brake.",
    "Turn off 'OP stops and holds'? Stops are handed back to you at walking pace again, and stock ACC's braking goes " +
    "through unchanged."),
  takeover_settings.KEY: (
    "Turn on Volvo V40 hands-off stop and go? At stops with no car ahead OP stops and holds the car and drives off itself. " +
    "Approaching OP's stop below 25 km/h the camera's automatic emergency braking is OFF until ACC re-engages above about " +
    "33 km/h (City Safety stays on). Takes effect next drive. Always be ready to brake.",
    "Turn off hands-off stop and go? OP's stops hand back to you again and the camera's AEB stays on. Takes effect next drive."),
  op_cmd_stop_settings.KEY: (
    "Turn on Volvo V40 commanded stop? Double-tap the dash LKA button at 30-45 km/h with no car ahead and feet off, and OP " +
    "brakes to a stop and holds the car, without a stop sign or a red light. Gas, brake or a car ahead ends it. Test only " +
    "on a quiet street or lot, and always be ready to brake.",
    "Turn off commanded stop? A double-tap of the LKA button does nothing again (it is logged as ignored)."),
  prefill_b5_settings.KEY: (
    "Turn on the Volvo V40 byte-5 pre-fill test? In openpilot's own stops the brake request is primed the way the stock " +
    "camera does it, so the brakes may bite sooner and harder than before. Closed lot only, and always be ready to brake.",
    "Turn off the byte-5 pre-fill test? openpilot's stops go back to the usual brake request within a second."),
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
