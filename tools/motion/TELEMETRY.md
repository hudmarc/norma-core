# Motion telemetry log format (v1, frozen 2026-12-06 03:00)

One file per session: `logs/motion/<YYYYmmdd-HHMMSS>.jsonl` (repo root, git-ignored). One JSON object per line.
Every record has `"type"` and `"t"` (Unix time, seconds, float, host clock). Units: positions in servo steps
(0..4095, 4096/rev) unless the key ends in `_rad`; voltage in V; temperature in deg C; load in 0.1 % of max torque
(signed, ST3215 0x3C bit 10 = sign); current raw ST3215 0x45 units (6.5 mA/unit per Feetech docs: verify).

## meta (first line)
`{"type":"meta","t":..,"v":1,"bus":"5B8E113005","source":"telemetry_logger","station":"ws://127.0.0.1:8889/api",
  "ranges":{"1":[min,max],...},"offsets":{"1":-1269,...},"note":"free text"}`

## servo (every new station frame, ~50 Hz; >= 20 Hz required)
`{"type":"servo","t":..,"age_ms":<frame age at read>,"m":[{"id":1,"pos":2057,"goal":2387,"speed":0,"load":-12,
  "current":3,"volt":12.5,"temp":29,"status":0,"torque":0,"moving":0,"stamp_ns":<station monotonic ns>,
  "err":null|"<station error text>"} x 8],"q_rad":[8 floats]|null}`
`q_rad`: joint angles from the frozen calibration (elrobot-ik MotorMapper), null when uncalibrated.
`status` is register 0x41 (bit0 voltage, bit1 angle sensor, bit2 overheat, bit3 overcurrent, bit5 overload).

## cmd (every command the station receives for the bus, from its command queue)
`{"type":"cmd","t":..,"kind":"sync_write|write|reg_write|action|reset|freeze_calibration|auto_calibrate|...",
  "address":<int|null>,"motors":{"1":<int value or hex string>,...},"raw":"<hex, optional>"}`
Goal writes are `kind:"sync_write", address:42` (0x2A); torque `address:40` (0x28).

## comm (bus/station communication problems)
`{"type":"comm","t":..,"kind":"frame_gap|motor_missing|station_error|reconnect","gap_ms":<float|null>,
  "motor":<int|null>,"detail":".."}`
`frame_gap` is written when two consecutive station frames are more than 60 ms apart (nominal 20 ms).

## event (written by the executor, test harness or operator tools)
`{"type":"event","t":..,"kind":"move_start|move_end|stop|hold|fault|note","id":"<move id>",
  "detail":{...}}`
- move_start detail: `{"target_xyz":[..],"target_rpy":[..]|null,"q_start_rad":[..],"q_goal_rad":[..],
  "speed":<steps/s or per-joint list>,"accel":..,"pred_min_clearance_m":..,"plan_ms":..,"stage":"phase1-lift|..."}`
- move_end detail: `{"status":"reached|stalled|timeout|unknown|not_executed|held|fault","duration_ms":..,
  "final_err_rad":[..]|null,"reason":".."}`
- stop / fault detail: `{"rule":"tracking|voltage|temperature|status|comm|torque_off|contact|operator",
  "value":..,"motor":..}`
