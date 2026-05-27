"""Realistic fab equipment + sensor + interlock catalog.

A real 300mm fab has dozens of tool types and 50-200 sensors per tool. This
module provides a representative slice — 10 tool types, ~30 unique sensor
names, ~20 interlock codes — sized to be meaningful but still hand-readable.

Production swap: replace the literals here with a query against the MES /
equipment master DB. The catalog's shape (sensor specs per tool, rules per
interlock code) stays the same.
"""

from __future__ import annotations
from typing import Optional

from .domain import Verdict, InterlockEvent
from .equipment import SensorSpec, EquipmentSpec, EquipmentRegistry
from .knowledge import KnowledgeBase, CallableRule


# ============================================================================
# Sensor templates per tool type
# Format: tool_type → { sensor_name: (nominal, sigma, hard_min, hard_max) }
# ============================================================================

TOOL_SPECS: dict = {
    "etcher_rie": {
        "chamber_pressure":    (10.0,   1.0,    0.0,     50.0),    # mTorr
        "chamber_temperature": (60.0,   3.0,    20.0,    150.0),
        "wall_temperature":    (80.0,   5.0,    30.0,    200.0),
        "wafer_temperature":   (40.0,   2.0,    -20.0,   100.0),
        "vacuum_level":        (5.0,    0.5,    0.0,     20.0),
        "foreline_pressure":   (1.0,    0.1,    0.0,     5.0),
        "gas_flow_ar":         (50.0,   5.0,    10.0,    100.0),
        "gas_flow_sf6":        (30.0,   3.0,    5.0,     60.0),
        "gas_flow_cf4":        (40.0,   4.0,    0.0,     80.0),
        "rf_power_forward":    (1500.0, 50.0,   1000.0,  2000.0),
        "rf_power_reflected":  (10.0,   5.0,    0.0,     50.0),
        "dc_bias_voltage":     (-300.0, 20.0,   -500.0,  -100.0),
        "esc_voltage":         (-500.0, 50.0,   -1000.0, -100.0),
        "he_cooling_pressure": (10.0,   1.0,    0.0,     30.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
        "door_position":       (0.0,    1.0,    0.0,     200.0),
        "chiller_temp":        (20.0,   2.0,    5.0,     50.0),
        "endpoint_signal":     (1.0,    0.1,    0.0,     5.0),
        "oes_intensity":       (1000.0, 100.0,  0.0,     5000.0),
        "toxic_gas_ppm":       (0.0,    0.1,    0.0,     5.0),
    },
    "etcher_icp": {
        "chamber_pressure":    (5.0,    0.5,    0.0,     30.0),
        "chamber_temperature": (50.0,   3.0,    20.0,    120.0),
        "vacuum_level":        (3.0,    0.3,    0.0,     15.0),
        "gas_flow_ar":         (40.0,   4.0,    10.0,    100.0),
        "gas_flow_o2":         (15.0,   2.0,    0.0,     50.0),
        "gas_flow_sf6":        (25.0,   3.0,    0.0,     60.0),
        "rf_power_source":     (2000.0, 100.0,  500.0,   3000.0),
        "rf_power_bias":       (300.0,  30.0,   100.0,   800.0),
        "plasma_density_e10":  (1.0,    0.1,    0.01,    10.0),
        "wafer_temperature":   (60.0,   3.0,    -20.0,   150.0),
        "he_cooling_pressure": (12.0,   1.0,    0.0,     30.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
        "oes_intensity":       (1500.0, 150.0,  0.0,     6000.0),
    },
    "cvd_pecvd": {
        "chamber_pressure":    (3.0,    0.3,    0.0,     8.0),     # Torr
        "chamber_temperature": (400.0,  10.0,   200.0,   600.0),
        "wall_temperature":    (250.0,  10.0,   100.0,   400.0),
        "wafer_temperature":   (350.0,  5.0,    200.0,   500.0),
        "humidity":            (15.0,   3.0,    0.0,     30.0),
        "gas_flow_sih4":       (15.0,   1.5,    0.0,     40.0),
        "gas_flow_nh3":        (50.0,   5.0,    0.0,     100.0),
        "gas_flow_n2":         (100.0,  10.0,   20.0,    300.0),
        "rf_power_forward":    (300.0,  20.0,   100.0,   1000.0),
        "heater_power":        (3000.0, 100.0,  500.0,   5000.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
        "door_position":       (0.0,    1.0,    0.0,     200.0),
    },
    "cvd_ald": {
        "chamber_pressure":    (1.0,    0.1,    0.0,     5.0),
        "chamber_temperature": (300.0,  5.0,    150.0,   500.0),
        "vacuum_level":        (5.0,    0.5,    0.0,     20.0),
        "gas_flow_sih4":       (10.0,   1.0,    0.0,     30.0),
        "gas_flow_n2":         (50.0,   5.0,    10.0,    150.0),
        "gas_flow_o2":         (5.0,    0.5,    0.0,     20.0),
        "heater_power":        (2500.0, 80.0,   500.0,   4000.0),
        "wafer_temperature":   (250.0,  3.0,    100.0,   450.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
    },
    "pvd_sputter": {
        "chamber_pressure":    (5.0,    0.5,    0.0,     20.0),    # mTorr
        "vacuum_level":        (1.0,    0.2,    0.0,     5.0),
        "gas_flow_ar":         (60.0,   5.0,    20.0,    150.0),
        "dc_bias_voltage":     (-500.0, 30.0,   -1000.0, -200.0),
        "wafer_temperature":   (150.0,  5.0,    50.0,    300.0),
        "chuck_rotation_rpm":  (60.0,   2.0,    0.0,     200.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
        "target_lifetime_pct": (50.0,   5.0,    0.0,     100.0),
    },
    "litho_scanner": {
        "chamber_temperature": (22.0,   0.05,   21.0,    23.0),    # ±0.05°C 정밀도
        "humidity":            (45.0,   1.0,    40.0,    50.0),
        "wafer_temperature":   (22.0,   0.1,    21.0,    23.0),
        "robot_arm_position":  (0.0,    0.5,    -150.0,  150.0),
        "door_position":       (0.0,    0.5,    0.0,     200.0),
        "stage_position_x":    (0.0,    0.001,  -300.0,  300.0),   # nm 정밀도
        "stage_position_y":    (0.0,    0.001,  -300.0,  300.0),
        "laser_power_mw":      (100.0,  5.0,    50.0,    200.0),
        "focus_offset_nm":     (0.0,    2.0,    -20.0,   20.0),
    },
    "cmp_polisher": {
        "chamber_temperature": (25.0,   1.0,    20.0,    35.0),
        "pcw_flow_lpm":        (15.0,   1.0,    5.0,     30.0),
        "chiller_temp":        (20.0,   1.0,    10.0,    30.0),
        "chuck_rotation_rpm":  (60.0,   3.0,    0.0,     150.0),
        "platen_rotation_rpm": (90.0,   3.0,    0.0,     150.0),
        "downforce_psi":       (5.0,    0.3,    0.0,     10.0),
        "slurry_flow_mlmin":   (200.0,  20.0,   50.0,    500.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
        "wafer_temperature":   (40.0,   3.0,    20.0,    80.0),
    },
    "implanter": {
        "chamber_pressure":    (0.001,  0.0001, 0.0,     0.01),    # very low
        "vacuum_level":        (0.001,  0.0001, 0.0,     0.01),
        "beam_current_ma":     (5.0,    0.3,    0.0,     20.0),
        "beam_energy_kev":     (50.0,   2.0,    5.0,     200.0),
        "wafer_tilt_deg":      (7.0,    0.2,    0.0,     60.0),
        "wafer_temperature":   (50.0,   5.0,    20.0,    200.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
        "toxic_gas_ppm":       (0.0,    0.1,    0.0,     5.0),
    },
    "rtp_furnace": {
        "chamber_temperature": (700.0,  20.0,   200.0,   1100.0),
        "wall_temperature":    (200.0,  10.0,   100.0,   400.0),
        "ramp_rate_cps":       (100.0,  10.0,   10.0,    250.0),
        "gas_flow_n2":         (200.0,  10.0,   50.0,    500.0),
        "gas_flow_o2":         (10.0,   1.0,    0.0,     50.0),
        "gas_flow_h2":         (25.0,   2.0,    0.0,     50.0),
        "wafer_temperature":   (700.0,  15.0,   200.0,   1100.0),
        "exhaust_flow_cfm":    (500.0,  30.0,   200.0,   1000.0),
    },
    "cleaner_wet_bench": {
        "humidity":            (40.0,   5.0,    0.0,     80.0),
        "chamber_temperature": (25.0,   2.0,    15.0,    80.0),
        "chemical_bath_temp":  (60.0,   2.0,    30.0,    90.0),
        "pcw_flow_lpm":        (10.0,   1.0,    2.0,     30.0),
        "chiller_temp":        (20.0,   2.0,    10.0,    40.0),
        "robot_arm_position":  (0.0,    2.0,    -150.0,  150.0),
        "exhaust_flow_cfm":    (500.0,  30.0,   200.0,   1000.0),
        "toxic_gas_ppm":       (0.0,    0.1,    0.0,     5.0),
        "ph_value":            (7.0,    0.5,    1.0,     14.0),
    },
}


# ============================================================================
# Equipment instances — what physically exists on the floor
# ============================================================================

EQUIPMENT_INSTANCES = [
    ("ETCH-RIE-01",  "etcher_rie"),
    ("ETCH-RIE-02",  "etcher_rie"),
    ("ETCH-ICP-01",  "etcher_icp"),
    ("CVD-PE-07",    "cvd_pecvd"),
    ("CVD-PE-08",    "cvd_pecvd"),
    ("CVD-ALD-03",   "cvd_ald"),
    ("PVD-SP-12",    "pvd_sputter"),
    ("LITHO-EUV-01", "litho_scanner"),
    ("CMP-01",       "cmp_polisher"),
    ("IMP-HE-01",    "implanter"),
    ("RTP-04",       "rtp_furnace"),
    ("WET-01",       "cleaner_wet_bench"),
]


# ============================================================================
# Interlock codes + their canonical primary sensors
# ============================================================================

INTERLOCK_CODES = [
    "PRESS_HIGH", "PRESS_LOW",
    "TEMP_OOR", "WAFER_TEMP_OOR",
    "HUMID_HIGH", "VAC_LEAK",
    "RF_FORWARD_OOR", "RF_REFLECTED_HIGH",
    "FLOW_LOW", "FLOW_HIGH",
    "BIAS_OOR", "HEATER_FAIL",
    "HE_COOLING_FAIL", "ROBOT_POS_FAULT",
    "DOOR_OPEN", "TOXIC_GAS_HIGH",
    "EXHAUST_LOW", "ESC_VOLTAGE_FAULT",
    "ENDPOINT_FAIL", "LASER_FAULT",
    "FOCUS_FAULT", "BEAM_FAULT",
    "TARGET_DEPLETED", "DOWNFORCE_FAULT",
    "PH_OOR", "STAGE_POS_FAULT",
]


# Maps interlock code → ordered list of candidate sensor names (first present wins).
CODE_TO_SENSORS = {
    "PRESS_HIGH":        ["chamber_pressure"],
    "PRESS_LOW":         ["chamber_pressure"],
    "TEMP_OOR":          ["chamber_temperature"],
    "WAFER_TEMP_OOR":    ["wafer_temperature"],
    "HUMID_HIGH":        ["humidity"],
    "VAC_LEAK":          ["vacuum_level"],
    "RF_FORWARD_OOR":    ["rf_power_forward", "rf_power_source"],
    "RF_REFLECTED_HIGH": ["rf_power_reflected"],
    "FLOW_LOW":          ["gas_flow_ar", "gas_flow_n2", "gas_flow_sih4", "slurry_flow_mlmin"],
    "FLOW_HIGH":         ["gas_flow_ar", "gas_flow_n2", "gas_flow_sih4"],
    "BIAS_OOR":          ["dc_bias_voltage", "rf_power_bias"],
    "HEATER_FAIL":       ["heater_power"],
    "HE_COOLING_FAIL":   ["he_cooling_pressure"],
    "ROBOT_POS_FAULT":   ["robot_arm_position"],
    "DOOR_OPEN":         ["door_position"],
    "TOXIC_GAS_HIGH":    ["toxic_gas_ppm"],
    "EXHAUST_LOW":       ["exhaust_flow_cfm"],
    "ESC_VOLTAGE_FAULT": ["esc_voltage"],
    "ENDPOINT_FAIL":     ["endpoint_signal"],
    "LASER_FAULT":       ["laser_power_mw"],
    "FOCUS_FAULT":       ["focus_offset_nm"],
    "BEAM_FAULT":        ["beam_current_ma"],
    "TARGET_DEPLETED":   ["target_lifetime_pct"],
    "DOWNFORCE_FAULT":   ["downforce_psi"],
    "PH_OOR":            ["ph_value"],
    "STAGE_POS_FAULT":   ["stage_position_x", "stage_position_y"],
}


def relevant_sensor_for(code: str, equipment: EquipmentSpec) -> Optional[str]:
    """Return the first sensor name from CODE_TO_SENSORS[code] that this
    equipment actually has, or None."""
    candidates = CODE_TO_SENSORS.get(code, [])
    for name in candidates:
        if name in equipment.sensor_specs:
            return name
    return None


# ============================================================================
# Sensor groupings for UI display
# ============================================================================

SENSOR_GROUPS = [
    ("챔버 환경",   {"chamber_pressure", "chamber_temperature", "wall_temperature", "humidity",
                    "vacuum_level", "foreline_pressure"}),
    ("가스 / MFC",  {n for n in [
        "gas_flow_ar", "gas_flow_n2", "gas_flow_o2", "gas_flow_sf6", "gas_flow_cf4",
        "gas_flow_sih4", "gas_flow_nh3", "gas_flow_h2", "slurry_flow_mlmin",
        "chemical_bath_temp", "ph_value",
    ]}),
    ("전력 / RF",   {"rf_power_forward", "rf_power_reflected", "rf_power_source",
                    "rf_power_bias", "dc_bias_voltage", "heater_power", "plasma_density_e10"}),
    ("웨이퍼",      {"wafer_temperature", "esc_voltage", "he_cooling_pressure", "wafer_tilt_deg"}),
    ("기계 / 위치", {"robot_arm_position", "door_position", "chuck_rotation_rpm",
                    "platen_rotation_rpm", "stage_position_x", "stage_position_y",
                    "downforce_psi", "ramp_rate_cps"}),
    ("냉각",        {"chiller_temp", "pcw_flow_lpm"}),
    ("공정 모니터", {"endpoint_signal", "oes_intensity", "laser_power_mw", "focus_offset_nm",
                    "beam_current_ma", "beam_energy_kev", "target_lifetime_pct"}),
    ("안전 / 환경", {"toxic_gas_ppm", "exhaust_flow_cfm"}),
]


def group_for_sensor(sensor_name: str) -> str:
    for group_name, members in SENSOR_GROUPS:
        if sensor_name in members:
            return group_name
    return "기타"


# ============================================================================
# Builders
# ============================================================================

def build_sensor_specs(tool_type: str) -> dict:
    template = TOOL_SPECS.get(tool_type, {})
    return {
        name: SensorSpec(name, *params)
        for name, params in template.items()
    }


def build_full_registry() -> EquipmentRegistry:
    reg = EquipmentRegistry()
    for eq_id, tool_type in EQUIPMENT_INSTANCES:
        reg.register(EquipmentSpec(
            equipment_id=eq_id,
            tool_type=tool_type,
            sensor_specs=build_sensor_specs(tool_type),
        ))
    return reg


# ============================================================================
# Rule factories
# ============================================================================

def _hard_limit_rule(sensor_name: str, near_threshold: float = 0.5):
    def f(event, equipment):
        v = event.sensor(sensor_name)
        spec = equipment.spec_for(sensor_name)
        if v is None or spec is None:
            return None, ""
        if v > spec.hard_max:
            return Verdict.GENUINE, f"{sensor_name}={v:.3g} > hard_max {spec.hard_max}"
        if v < spec.hard_min:
            return Verdict.GENUINE, f"{sensor_name}={v:.3g} < hard_min {spec.hard_min}"
        if abs(v - spec.nominal) < spec.sigma * near_threshold:
            return Verdict.NUISANCE, f"{sensor_name} near nominal"
        return None, ""
    return f


def _zscore_rule(sensor_name: str, genuine_z: float = 4.0, nuisance_z: float = 1.0):
    def f(event, equipment):
        v = event.sensor(sensor_name)
        spec = equipment.spec_for(sensor_name)
        if v is None or spec is None or spec.sigma == 0:
            return None, ""
        z = (v - spec.nominal) / spec.sigma
        if abs(z) > genuine_z:
            return Verdict.GENUINE, f"{sensor_name} z={z:+.1f} (extreme)"
        if abs(z) < nuisance_z:
            return Verdict.NUISANCE, f"{sensor_name} z={z:+.1f} (within {nuisance_z}σ)"
        return None, ""
    return f


def _multi_sensor_rule(sensor_names: list, factory):
    """Try each candidate sensor in order; first that fires returns."""
    fns = [(n, factory(n)) for n in sensor_names]
    def f(event, equipment):
        for name, fn in fns:
            if equipment.spec_for(name) is None:
                continue
            v, reason = fn(event, equipment)
            if v is not None:
                return v, reason
        return None, ""
    return f


def build_full_kb() -> KnowledgeBase:
    kb = KnowledgeBase()

    rules = [
        ("R-PRESS-HIGH",   "압력 hard limit 초과 = genuine",
            ("PRESS_HIGH",), _hard_limit_rule("chamber_pressure")),
        ("R-PRESS-LOW",    "압력 hard limit 미달 = genuine",
            ("PRESS_LOW",), _hard_limit_rule("chamber_pressure")),
        ("R-TEMP-OOR",     "챔버 온도 4σ 초과 = genuine",
            ("TEMP_OOR",), _zscore_rule("chamber_temperature")),
        ("R-WAFER-TEMP",   "웨이퍼 온도 이상",
            ("WAFER_TEMP_OOR",), _zscore_rule("wafer_temperature", genuine_z=3.0)),
        ("R-HUMID",        "습도 hard limit 초과 (수분 침투)",
            ("HUMID_HIGH",), _hard_limit_rule("humidity")),
        ("R-VAC",          "진공 누설",
            ("VAC_LEAK",), _hard_limit_rule("vacuum_level")),
        ("R-RF-FWD",       "RF forward 출력 이상",
            ("RF_FORWARD_OOR",),
            _multi_sensor_rule(["rf_power_forward", "rf_power_source"],
                               lambda n: _zscore_rule(n, genuine_z=3.0))),
        ("R-RF-REFL",      "RF reflected 과대 (매칭 불량)",
            ("RF_REFLECTED_HIGH",), _hard_limit_rule("rf_power_reflected")),
        ("R-FLOW-LOW",     "가스 유량 하한 미달",
            ("FLOW_LOW",),
            _multi_sensor_rule(
                ["gas_flow_ar", "gas_flow_n2", "gas_flow_sih4", "gas_flow_o2", "slurry_flow_mlmin"],
                _hard_limit_rule)),
        ("R-FLOW-HIGH",    "가스 유량 상한 초과",
            ("FLOW_HIGH",),
            _multi_sensor_rule(
                ["gas_flow_ar", "gas_flow_n2", "gas_flow_sih4", "gas_flow_o2"],
                _hard_limit_rule)),
        ("R-BIAS",         "DC bias 이상",
            ("BIAS_OOR",), _zscore_rule("dc_bias_voltage", genuine_z=3.0)),
        ("R-HEATER",       "Heater power 이상",
            ("HEATER_FAIL",), _zscore_rule("heater_power", genuine_z=3.0)),
        ("R-HE-COOL",      "He 냉각 가스 압력 하한",
            ("HE_COOLING_FAIL",), _hard_limit_rule("he_cooling_pressure")),
        ("R-ROBOT",        "로봇암 위치 이상",
            ("ROBOT_POS_FAULT",), _zscore_rule("robot_arm_position", genuine_z=3.0, nuisance_z=0.5)),
        ("R-DOOR",         "도어 비정상 개방",
            ("DOOR_OPEN",), _hard_limit_rule("door_position")),
        ("R-TOXIC",        "독성 가스 검출",
            ("TOXIC_GAS_HIGH",), _hard_limit_rule("toxic_gas_ppm")),
        ("R-EXHAUST",      "배기 유량 미달",
            ("EXHAUST_LOW",), _hard_limit_rule("exhaust_flow_cfm")),
        ("R-ESC",          "ESC 전압 이상",
            ("ESC_VOLTAGE_FAULT",), _zscore_rule("esc_voltage", genuine_z=3.0)),
        ("R-ENDPOINT",     "엔드포인트 신호 이상 (etch)",
            ("ENDPOINT_FAIL",), _zscore_rule("endpoint_signal", genuine_z=3.0)),
        ("R-LASER",        "Litho 레이저 출력 이상",
            ("LASER_FAULT",), _zscore_rule("laser_power_mw", genuine_z=3.0)),
        ("R-FOCUS",        "Litho focus offset 이상",
            ("FOCUS_FAULT",), _zscore_rule("focus_offset_nm", genuine_z=3.0)),
        ("R-BEAM",         "Implanter 빔 전류 이상",
            ("BEAM_FAULT",), _zscore_rule("beam_current_ma", genuine_z=3.0)),
        ("R-TARGET",       "Sputter target 수명 임계",
            ("TARGET_DEPLETED",),
            lambda ev, eq: (
                (Verdict.GENUINE, f"target={ev.sensor('target_lifetime_pct'):.0f}% 미만") if
                (ev.sensor("target_lifetime_pct") is not None
                 and ev.sensor("target_lifetime_pct") < 10) else (None, "")
            )),
        ("R-DOWNFORCE",    "CMP downforce 이상",
            ("DOWNFORCE_FAULT",), _zscore_rule("downforce_psi", genuine_z=3.0)),
        ("R-PH",           "Wet bench pH 이상",
            ("PH_OOR",), _zscore_rule("ph_value", genuine_z=3.0)),
        ("R-STAGE",        "Litho 스테이지 위치 이상",
            ("STAGE_POS_FAULT",),
            _multi_sensor_rule(["stage_position_x", "stage_position_y"],
                               lambda n: _zscore_rule(n, genuine_z=3.0))),
    ]

    for rule_id, desc, codes, fn in rules:
        kb.add(CallableRule(
            rule_id=rule_id,
            description=desc,
            interlock_codes=codes,
            rule_func=fn,
        ))

    return kb
