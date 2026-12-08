"""Confirmation text for parked vehicle preferences."""

VEHICLE_BOOL_KEYS = frozenset(("AlphaLongitudinalEnabled", "SubaruAvhStartup", "SubaruStopStartOff", "SubaruSNG", "SubaruRedneckCruise",
                              "GMPedalLongitudinal", "DisableOpenpilotLongitudinal", "LongPitch", "VoltSNG", "SNGHack", "GMAutoHold", "VoltOnePedalMode",
                              "TeslaCoopSteering", "TeslaAOLScreenTap", "TeslaAOLDisengageOnBrake",
                              "RemoteStartBootsComma", "HKGRemoteStartBootsComma", "IgnoreIgnitionLine", "TeslaWakeOnCAN",
                              "VolvoC1ResumeAssist", "VolvoC1BrakeTest", "VolvoC1OpBraking", "VolvoC1OpStopBraking",
                              "VolvoNvmeStorage", "VolvoC1OpDeepen", "VolvoC1OpFullStop",
                              "VolvoC1C3", "VolvoC1Takeover"))


def confirmation_question(request):
  if request.key == "VolvoC1BrakeTest":  # Off or a depth, not On/Off
    if request.value not in ("Off", "-1.0", "-1.5", "-2.0"):
      raise ValueError("Unsupported vehicle preference value")
    if request.value != "Off":
      return (f"Set the Volvo V40 brake test to {request.value} m/s^2? Flipping the LKA button with OP long active above " +
              "30 km/h and no lead makes StarPilot brake at that depth for up to 4 s. Stock ACC may switch off until the " +
              "next ignition cycle.")
    return "Turn off the Volvo V40 brake test? The LKA button goes back to normal."
  if request.value not in ("On", "Off"):
    raise ValueError("Unsupported vehicle preference value")
  verb = "Enable" if request.value == "On" else "Disable"
  from openpilot.starpilot.ui.panda_wake_feature import LABELS
  if request.key in LABELS:
    return f"{verb} {LABELS[request.key][0].lower()}? This changes Panda firmware after the next device restart."
  if request.key == "AlphaLongitudinalEnabled":
    return (f"{verb} Alpha Longitudinal after the next startup? StarPilot will request speed control instead of factory ACC. " +
            "Automatic Emergency Braking may be disabled; exact startup checks still apply.")
  if request.key == "GMPedalLongitudinal":
    return (f"{verb} Pedal Speed Control after the next startup? " +
            "A compatible connected interceptor must be detected before StarPilot can control it.")
  if request.key == "DisableOpenpilotLongitudinal":
    verb = "Turn off" if request.value == "On" else "Turn on"
    return f"{verb} StarPilot speed control after the next startup? Steering stays unchanged."
  if request.key == "SubaruAvhStartup":
    return f"{verb} AVH ON at the next startup? A bounded request runs once in Park with the engine running."
  if request.key == "SubaruStopStartOff":
    return f"{verb} Stop/Start OFF at the next startup? A bounded request runs once while stationary in Park or Neutral."
  if request.key == "SubaruSNG":
    return f"{verb} Subaru stop-and-go assistance after the next startup? Factory ACC retains speed control."
  if request.key == "SubaruRedneckCruise":
    return f"{verb} software cruise after the next startup? Stock ACC keeps pedal control."
  if request.key == "SNGHack":
    return f"{verb} Toyota stop-and-go assistance after the next startup?"
  if request.key == "VoltSNG":
    return f"{verb} Volt stop-and-go assistance after the next startup?"
  if request.key == "GMAutoHold":
    from opendbc.car.gm.values import CAR
    release = "gas" if request.vehicle_fingerprint == CAR.BUICK_LACROSSE else "gas or regen paddle"
    return f"{verb} Automatic Brake Hold after the next startup? Press the {release} to release a hold."
  if request.key == "VoltOnePedalMode":
    return f"{verb} Volt one-pedal driving after the next startup? Lifting off the accelerator can apply the brakes with cruise disengaged and cruise main on."
  if request.key == "LongPitch":
    return f"{verb} compensation for road grade? This refreshes during the drive."
  if request.key == "TeslaCoopSteering":
    return f"{verb} Tesla cooperative steering after the next startup? Light steering input adjusts the assisted steering angle within its limits."
  if request.key == "TeslaAOLScreenTap":
    return f"{verb} three-finger screen taps for Always On Lateral after the next startup? Cruise control stays independent."
  if request.key == "TeslaAOLDisengageOnBrake":
    return f"{verb} disarming Always On Lateral with the brake after the next startup? This applies with either Tesla harness."
  if request.key == "VolvoC1ResumeAssist":
    if request.value == "On":
      return "Turn on Volvo V40 Resume Assist? StarPilot will press Resume for stock ACC when the lead pulls away from a standstill."
    return "Turn off Volvo V40 Resume Assist? You will press Resume yourself after a stock ACC stop."
  if request.key == "VolvoC1OpDeepen":
    if request.value == "On":
      return ("Turn on Volvo V40 'OP brakes harder than ACC' (test)? While stock ACC brakes, OP may brake harder when it " +
              "needs to, never softer. Always be ready to brake.")
    return "Turn off 'OP brakes harder than ACC'? Stock ACC's braking goes through unchanged again."
  if request.key == "VolvoC1OpFullStop":
    if request.value == "On":
      return ("Turn on Volvo V40 'OP full stop' (test)? At a stop with no car ahead OP stops and holds the car; press " +
              "the gas to go. Always be ready to brake.")
    return "Turn off 'OP full stop'? Stops are handed back to you at walking pace again."
  if request.key == "VolvoC1C3":
    if request.value == "On":
      return ("Turn on the V40 C3 hold test? At OP's full stop OP tries to hold the car by showing stock ACC as off. " +
              "Test it in an empty car park first; an ACC fault may need an ignition cycle. Always be ready to brake.")
    return "Turn off the C3 hold test? Full stops hand over at the line again."
  if request.key == "VolvoC1Takeover":
    if request.value == "On":
      return ("Turn on the V40 Full ACC takeover PoC? This turns OFF City Safety / AEB the whole time OP is engaged " +
              "(it still works when OP is off), to hold the car at stops. Test in an empty car park first; disengage " +
              "with the brake or gas. Takes effect next drive. Always be ready to brake.")
    return "Turn off the Full ACC takeover PoC? Stock ACC and City Safety / AEB run normally with OP again."
  if request.key == "VolvoNvmeStorage":
    if request.value == "On":
      return ("Record drives to the NVMe drive after the next reboot? If openpilot then reports loggerd not running " +
              "or won't engage right after going onroad, turn this off again.")
    return "Record drives to internal storage after the next reboot? Drives on the NVMe drive stay on it."
  if request.key == "VolvoC1OpStopBraking":
    if request.value == "On":
      return ("Turn on Volvo V40 OP braking for stops (test)? When StarPilot slows for a stop sign or a red light it " +
              "may brake itself above 15 km/h, then cancels stock ACC with an alert so you finish the stop.")
    return "Turn off Volvo V40 OP braking for stops? StarPilot only coasts toward stops again."
  if request.key == "VolvoC1OpBraking":
    if request.value == "On":
      return ("Turn on Volvo V40 OP braking (alpha)? Behind a lead above 20 km/h StarPilot may brake itself down to about -1.5 m/s^2; " +
              "stock ACC still does firmer braking and stops. Stock ACC may switch off if the car objects.")
    return "Turn off Volvo V40 OP braking? StarPilot goes back to coasting only; stock ACC does all braking."
  raise ValueError("Unsupported vehicle preference")
