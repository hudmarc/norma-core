/// ST3215 motor settings presets

// ============================================================================
// Default Motor Settings
// ============================================================================

/// Default max torque
pub const DEFAULT_MAX_TORQUE: u16 = 500;

/// Default protection current
pub const DEFAULT_PROTECTION_CURRENT: u16 = 500; // 260;

/// Default overload torque (%): output above this starts the overload protection timer. Was 25.
pub const DEFAULT_OVERLOAD_TORQUE: u8 = 50;

/// Default protection time (10 ms units, one byte: 254 = 2.54 s, the longest the servo allows): how long
/// the output may stay above DEFAULT_OVERLOAD_TORQUE before the overload protection cuts it.
/// 4 s was asked for (2026-12-06); this is as close as the register goes.
pub const DEFAULT_PROTECTION_TIME: u8 = 254;

/// Default acceleration
pub const DEFAULT_ACCEL: u8 = 254;

/// Default torque limit
pub const DEFAULT_TORQUE_LIMIT: u16 = 500;

/// PID configuration for a motor bus
#[derive(Clone, Copy, Debug)]
pub struct PidConfig {
    pub p: u8,
    pub i: u8,
    pub d: u8,
}

/// PID config for ElRobot (8-motor arm), written on Save. P was 16: under gravity the joints settled
/// 25-29 steps short on 12 V servos and 40-90 on 7.4 V ones (2026-12-06); 32 (Feetech's default)
/// roughly halves that.
pub const ELROBOT_PID: PidConfig = PidConfig { p: 32, i: 0, d: 0 };

/// PID config for ElRobot during Auto Calibrate: its end-stop stall detection was tuned at P 16.
pub const ELROBOT_CALIBRATION_PID: PidConfig = PidConfig { p: 16, i: 0, d: 0 };

/// PID config for SO101 (6-motor arm)
pub const SO101_PID: PidConfig = PidConfig { p: 16, i: 8, d: 32 };

/// Returns the appropriate PID config based on motor count
pub fn pid_config_for_motor_count(max_motors_cnt: u8) -> PidConfig {
    match max_motors_cnt {
        6 => SO101_PID,
        8 => ELROBOT_PID,
        _ => ELROBOT_PID, // default fallback
    }
}

/// The PID used while Auto Calibrate sweeps the joints (ElRobot keeps its softer original gain).
pub fn calibration_pid_config_for_motor_count(max_motors_cnt: u8) -> PidConfig {
    match max_motors_cnt {
        6 => SO101_PID,
        _ => ELROBOT_CALIBRATION_PID,
    }
}

// ============================================================================
// Calibration Motor Settings
// ============================================================================

/// Sweep speed during calibration
pub const CALIBRATION_SPEED: u16 = 365;

/// Sweep acceleration during calibration
pub const CALIBRATION_ACCEL: u8 = 50;

/// Torque limit during calibration
pub const CALIBRATION_TORQUE_LIMIT: u16 = 300;
