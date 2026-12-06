from elrobot_ik.station import registers as R
from tests.helpers import make_snapshot


def test_present_position_plain():
    assert R.present_position(make_snapshot(2048)) == 2048


def test_present_position_sign_bit_is_normalized():
    # 0x8000 | 100 means "-100" on the servo; normalized into 0..4095 it wraps to 3996.
    assert R.normalize_position(0x8000 | 100) == 3996
    assert R.present_position(make_snapshot(0x8000 | 100)) == 3996


def test_voltage_and_torque():
    snap = make_snapshot(10, voltage_v=12.3, torque=False)
    assert abs(R.voltage_v(snap) - 12.3) < 1e-9
    assert R.torque_enabled(snap) is False


def test_status_zero_is_no_error():
    assert R.has_error(make_snapshot(10, status=0)) is False
    assert R.has_error(make_snapshot(10, status=0x20)) is True


def test_short_snapshot_is_error():
    # A motor that has just connected can publish a truncated snapshot.
    short = make_snapshot(10)[:0x30]
    assert R.has_error(short) is True
    assert R.present_position(short) == 0
    assert R.voltage_v(short) == 0.0


def test_status_flags_name_the_protection_that_tripped():
    """An overloaded servo cuts its output: the arm API must say which protection, not just 'error'."""
    assert R.status_flags(make_snapshot(10, status=0)) == []
    assert R.status_flags(make_snapshot(10, status=0x20)) == ["overload"]
    assert R.status_flags(make_snapshot(10, status=0x09)) == ["voltage out of range", "overcurrent"]
    assert R.status_flags(make_snapshot(10)[:0x30]) == []


def _raw_snapshot(**at: int) -> bytes:
    """A full snapshot with bytes set at literal addresses (independent of the module's constants)."""
    buf = bytearray(0x47)
    buf[0x3E] = 124  # 12.4 V, this arm's supply
    for addr, value in at.items():
        buf[int(addr, 16)] = value
    return bytes(buf)


def test_status_register_is_0x41_not_the_async_write_flag():
    """Regression: the status byte is 0x41 (memory.rs `Status => (0x41, 1, ..)`); 0x40 is the async-write
    flag. Reading 0x40 hid every protection trip (overload, overheat, overcurrent) from the API."""
    assert R.ADDR_STATUS == 0x41
    overload = _raw_snapshot(**{"0x41": 0x20})
    assert R.has_error(overload) is True
    assert R.status_flags(overload) == ["overload"]
    async_flag_only = _raw_snapshot(**{"0x40": 0x01})
    assert R.has_error(async_flag_only) is False
    assert R.status_flags(async_flag_only) == []


def test_register_addresses_match_the_driver_table():
    # software/drivers/st3215/src/protocol/memory.rs, RamRegister
    assert (R.ADDR_TORQUE_ENABLE, R.ADDR_ACCEL, R.ADDR_GOAL_POSITION, R.ADDR_GOAL_SPEED, R.ADDR_TORQUE_LIMIT) == \
        (0x28, 0x29, 0x2A, 0x2E, 0x30)
    assert (R.ADDR_PRESENT_POSITION, R.ADDR_PRESENT_SPEED, R.ADDR_PRESENT_LOAD, R.ADDR_PRESENT_VOLTAGE,
            R.ADDR_PRESENT_TEMPERATURE, R.ADDR_MOVING, R.ADDR_PRESENT_CURRENT) == (0x38, 0x3A, 0x3C, 0x3E, 0x3F, 0x42, 0x45)
    assert R.SNAPSHOT_SIZE == 0x45 + 2  # EEPROM + RAM up to Present Current, as the driver reads it


def test_voltage_bit_alone_is_benign_while_the_measured_voltage_is_in_band():
    """At 12.3-12.5 V the servos' restored 12.0 V EEPROM limit sets the voltage bit permanently; it must not
    make every motor report an error (that would refuse every move). Outside the band it is a fault."""
    for volts in (12.3, 12.5, 7.4, 5.0):
        assert R.has_error(make_snapshot(10, voltage_v=volts, status=0x01)) is False, volts
        assert R.status_flags(make_snapshot(10, voltage_v=volts, status=0x01)) == ["voltage out of range"]
    for volts in (4.0, 13.5, 0.0):
        assert R.has_error(make_snapshot(10, voltage_v=volts, status=0x01)) is True, volts
    # any other bit is a fault whatever the voltage
    assert R.has_error(make_snapshot(10, voltage_v=12.4, status=0x21)) is True
    assert R.blocking_status(make_snapshot(10, voltage_v=12.4, status=0x21)) == 0x20


def test_telemetry_decoders():
    snap = make_snapshot(1000, goal=1200, speed=300, accel=7, temperature_c=41)
    assert (R.goal_position(snap), R.goal_speed(snap), R.accel(snap), R.temperature_c(snap)) == (1200, 300, 7, 41)
    assert R.present_speed(bytes(0x3A) + (0x8000 | 50).to_bytes(2, "little") + bytes(11)) == -50
