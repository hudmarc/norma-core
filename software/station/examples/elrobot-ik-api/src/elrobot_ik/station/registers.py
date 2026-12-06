"""Parse the ST3215 register snapshot carried in InferenceState.MotorState.state.

Layout: EEPROM 0x00..0x27 followed by RAM 0x28..0x46, 0x47 bytes total.
All multi-byte values are little-endian u16.

Addresses follow the station driver's table (software/drivers/st3215/src/protocol/memory.rs).
"""

ADDR_TORQUE_ENABLE = 0x28
ADDR_ACCEL = 0x29  # u8, unit ACCEL_UNIT_STEPS_S2; 0 = no ramp (the servo's maximum acceleration)
ADDR_GOAL_POSITION = 0x2A
ADDR_GOAL_TIME = 0x2C
ADDR_GOAL_SPEED = 0x2E  # u16 steps/s; 0 = the servo's maximum speed
ADDR_TORQUE_LIMIT = 0x30  # RAM, u16 0..1000 = 0..100 % of stall torque (power-up value: EEPROM max torque)
ADDR_LOCK = 0x37
ADDR_PRESENT_POSITION = 0x38
ADDR_PRESENT_SPEED = 0x3A
ADDR_PRESENT_LOAD = 0x3C
ADDR_PRESENT_VOLTAGE = 0x3E  # u8, 0.1 V
ADDR_PRESENT_TEMPERATURE = 0x3F  # u8, deg C
ADDR_ASYNC_WRITE_FLAG = 0x40  # not a status: the reg-write (async) pending flag
ADDR_STATUS = 0x41  # protection flags, see STATUS_BITS (memory.rs: Status => (0x41, 1, "Motor Status"))
ADDR_MOVING = 0x42
ADDR_PRESENT_CURRENT = 0x45
SNAPSHOT_SIZE = 0x47

STEPS_PER_REV = 4096  # 12-bit magnetic encoder, one turn
MAX_STEP = STEPS_PER_REV - 1
_SIGN_BIT = 0x8000

# Acceleration register unit. Feetech STS/SMS servo docs and delicate-ai's executor give 100 steps/s^2 per LSB;
# NOT verified on this arm (see the motion_profile module): every profile computation goes through this constant.
ACCEL_UNIT_STEPS_S2 = 100

# Status register bits (Feetech STS/ST3215): the servo sets them when a protection trips, and
# overload / overheat / overcurrent also cut its output (the joint goes limp until cleared).
STATUS_VOLTAGE_BIT = 0x01
STATUS_BITS = {0: "voltage out of range", 1: "angle sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}
# The voltage bit compares the supply with the servo's EEPROM limits, and a servo reset (Auto Calibrate)
# restores a 12.0 V maximum, below this arm's 12.3-12.5 V supply: the bit is then set permanently on a
# healthy arm (the station's ST3215_IGNORE_VOLTAGE_ERROR=1 exists for the same reason). The measured
# voltage is the truth: while it reads inside this band the bit alone is not an error. Below the band
# (brown-out) or above it (wrong supply) it is. Motion additionally refuses / stops below
# Settings.min_voltage_v (10.2 V) on the arm it drives.
VOLTAGE_BIT_BENIGN_V = (4.5, 13.0)


def _u16(data: bytes, addr: int) -> int:
    if len(data) < addr + 2:
        return 0
    return int.from_bytes(data[addr : addr + 2], "little")


def _u8(data: bytes, addr: int) -> int:
    if len(data) <= addr:
        return 0
    return data[addr]


def _signed(raw: int, sign_bit: int) -> int:
    """Feetech sign-magnitude: bit `sign_bit` set = negative."""
    magnitude = raw & ((1 << sign_bit) - 1)
    return -magnitude if raw & (1 << sign_bit) else magnitude


def normalize_position(raw: int) -> int:
    """Strip the servo's sign bit so a position is always 0..4095."""
    if raw & _SIGN_BIT:
        magnitude = raw & MAX_STEP
        return (MAX_STEP + 1 - magnitude) & MAX_STEP
    return raw & MAX_STEP


def present_position(data: bytes) -> int:
    return normalize_position(_u16(data, ADDR_PRESENT_POSITION))


def goal_position(data: bytes) -> int:
    return normalize_position(_u16(data, ADDR_GOAL_POSITION))


def goal_speed(data: bytes) -> int:
    return _u16(data, ADDR_GOAL_SPEED)


def accel(data: bytes) -> int:
    return _u8(data, ADDR_ACCEL)


def present_speed(data: bytes) -> int:
    """Steps/s, signed."""
    return _signed(_u16(data, ADDR_PRESENT_SPEED), 15)


def present_load(data: bytes) -> int:
    """0.1 % of stall torque, signed (sign = direction)."""
    return _signed(_u16(data, ADDR_PRESENT_LOAD), 10)


def voltage_v(data: bytes) -> float:
    return _u8(data, ADDR_PRESENT_VOLTAGE) * 0.1


def temperature_c(data: bytes) -> int:
    return _u8(data, ADDR_PRESENT_TEMPERATURE)


def torque_enabled(data: bytes) -> bool:
    return _u8(data, ADDR_TORQUE_ENABLE) != 0


def status(data: bytes) -> int:
    """The raw status byte (0 when the snapshot is truncated: check `complete` first)."""
    return _u8(data, ADDR_STATUS)


def complete(data: bytes) -> bool:
    return len(data) >= SNAPSHOT_SIZE


def voltage_bit_benign(data: bytes) -> bool:
    """True when the measured voltage is inside VOLTAGE_BIT_BENIGN_V (the voltage flag alone is then no fault)."""
    lo, hi = VOLTAGE_BIT_BENIGN_V
    return lo <= voltage_v(data) <= hi


def blocking_status(data: bytes) -> int:
    """Status bits that are faults: every protection bit, the voltage bit only outside the benign band."""
    v = status(data)
    if voltage_bit_benign(data):
        v &= ~STATUS_VOLTAGE_BIT
    return v


def has_error(data: bytes) -> bool:
    """True when a fault flag is set in the status register or the snapshot is truncated."""
    if not complete(data):
        return True
    return blocking_status(data) != 0


def status_flags(data: bytes) -> list[str]:
    """Names of the protection flags set in the status register (raw: the benign voltage bit included;
    empty when healthy or truncated)."""
    if len(data) <= ADDR_STATUS:
        return []
    v = data[ADDR_STATUS]
    known = sum(1 << b for b in STATUS_BITS)
    return [name for bit, name in STATUS_BITS.items() if v & (1 << bit)] + \
        ([f"unknown bits 0x{v & ~known:02x}"] if v & ~known else [])
