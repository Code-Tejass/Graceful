"""Fixed system constants (thesis Appendix A) and file locations."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IRRADIANCE_CSV = os.path.join(ROOT, "data", "irradiance_athens_2016_2025.csv")
MODEL_TABLE_CSV = os.path.join(ROOT, "data", "model_power_table.csv")
RESULTS_DIR = os.path.join(ROOT, "results")

# Charging chain
PANEL_EFFICIENCY = 0.20
CONTROLLER_EFFICIENCY = 0.87          # MPPT charge controller
BATTERY_CHARGE_EFFICIENCY = 0.95

# Discharge side
DC_DC_EFFICIENCY = 0.90
IDLE_POWER_W = 4.1
SLEEP_POWER_W = 0.5
MIN_SOC_FRACTION = 0.20               # depth-of-discharge floor
IMAGES_PER_HOUR = 100_000

# Graceful selector
K_DESCENT = 2.0                       # max accuracy drop per hour, % points
SLEEP_SCORE_FLOOR = 0.10
IRRADIANCE_NORMALIZER_WM2 = 800.0
DAYLIGHT_NORMALIZER_H = 8.0
LATITUDE = 33.9519                    # Athens, Georgia

# Batch-normalization recalibration energy per model (J), Jetson Orin
BN_CALIBRATION_ENERGY_J = {2: 234.0, 6: 176.0, 8: 185.0,
                           12: 217.0, 17: 262.0, 20: 360.0}

# Evaluation
TRAIN_WINDOW = ("2016-01-01", "2020-12-31")
TEST_WINDOW = ("2021-01-01", "2025-12-30")
FORECAST_NOISE_SIGMA = 0.20
FORECAST_SEED = 42
PANELS_M2 = (0.5, 0.25, 0.15)
BATTERIES_WH = (100.0, 85.0, 65.0, 45.0)
CELLS = [(p, b) for p in PANELS_M2 for b in BATTERIES_WH]
