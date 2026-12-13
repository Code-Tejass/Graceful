"""The four policies: Graceful and the three fixed-model baselines.

Every policy passes a feasibility gate (thesis Section 4.1): the battery may
never be driven below its floor. Graceful falls back to a smaller model; a
fixed baseline has no other model, so it sleeps.
"""

import math
from datetime import timedelta

import pandas as pd

import config as C

SLEEP = "sleep"


class Policy:
    """Shared energy model, feasibility gate and BN-recalibration bookkeeping."""

    def __init__(self, panel_area, battery_wh, model_table=C.MODEL_TABLE_CSV):
        self.panel_area = panel_area
        self.battery_wh = battery_wh
        self.min_soc_wh = battery_wh * C.MIN_SOC_FRACTION

        table = pd.read_csv(model_table).sort_values("avg_top1")
        self.model_ids = [int(m) for m in table["model_id"]]   # smallest -> largest
        self.accuracy = dict(zip(self.model_ids, table["avg_top1"]))

        # Battery drain for one hour of work (Equations 3.2-3.4)
        self.drain_wh = {}
        for _, row in table.iterrows():
            active_s = min(C.IMAGES_PER_HOUR / row["throughput_img_s"], 3600)
            jetson_wh = (row["avg_power_w"] * active_s / 3600
                         + C.IDLE_POWER_W * (3600 - active_s) / 3600)
            self.drain_wh[int(row["model_id"])] = jetson_wh / C.DC_DC_EFFICIENCY
        self.drain_wh[SLEEP] = C.SLEEP_POWER_W / C.DC_DC_EFFICIENCY
        self.reset()

    def reset(self):
        self.calibrated = set()

    def charge_wh(self, irradiance):
        """Energy stored from one hour of irradiance (Equation 3.1)."""
        return (irradiance * self.panel_area * C.PANEL_EFFICIENCY
                * C.CONTROLLER_EFFICIENCY * C.BATTERY_CHARGE_EFFICIENCY)

    def step(self, soc, day, hour, irradiance, forecast):
        """Choose this hour's model. Returns (model_id or SLEEP, BN energy in J)."""
        choice = self._feasible(soc, self.choose(soc, day, hour, irradiance, forecast))
        bn_j = 0.0
        if choice != SLEEP and choice not in self.calibrated:
            bn_j = C.BN_CALIBRATION_ENERGY_J[choice]
            self.calibrated.add(choice)
        return choice, bn_j

    def choose(self, soc, day, hour, irradiance, forecast):
        raise NotImplementedError

    def _feasible(self, soc, choice):
        """Largest model up to `choice` whose hour fits above the battery floor."""
        if choice == SLEEP:
            return SLEEP
        usable = soc - self.min_soc_wh
        for i in range(self.model_ids.index(choice), -1, -1):
            if self.drain_wh[self.model_ids[i]] <= usable:
                return self.model_ids[i]
        return SLEEP


class FixedModel(Policy):
    """Runs one model in every hour the battery allows, otherwise sleeps."""

    def _feasible(self, soc, choice):
        fits = self.drain_wh[choice] <= soc - self.min_soc_wh
        return choice if fits else SLEEP


class AlwaysLowest(FixedModel):
    def choose(self, *_):
        return self.model_ids[0]


class AlwaysMiddle(FixedModel):
    def choose(self, *_):
        return self.model_ids[len(self.model_ids) // 2]


class AlwaysHighest(FixedModel):
    def choose(self, *_):
        return self.model_ids[-1]


BASELINES = {"always_lowest": AlwaysLowest,
             "always_middle": AlwaysMiddle,
             "always_highest": AlwaysHighest}


class Graceful(Policy):
    """Score -> smooth -> map to a model -> constrain (thesis Chapter 4)."""

    def __init__(self, panel_area, battery_wh, w_soc, w_sun, w_now, w_fcst,
                 alpha, model_table=C.MODEL_TABLE_CSV):
        if abs(w_soc + w_sun + w_now + w_fcst - 1.0) > 1e-6:
            raise ValueError("score weights must sum to 1")
        self.w_soc, self.w_sun, self.w_now, self.w_fcst = w_soc, w_sun, w_now, w_fcst
        self.alpha = alpha
        self._sun_cache = {}
        super().__init__(panel_area, battery_wh, model_table)

    def reset(self):
        super().reset()
        self.last_model = None    # None after sleeping
        self.score = None         # smoothed score

    def step(self, soc, day, hour, irradiance, forecast):
        choice, bn_j = super().step(soc, day, hour, irradiance, forecast)
        self.last_model = None if choice == SLEEP else choice
        return choice, bn_j

    def choose(self, soc, day, hour, irradiance, forecast):
        score = self._score(soc, day, hour, irradiance, forecast)
        if self.score is not None:
            score = self.alpha * score + (1.0 - self.alpha) * self.score
        self.score = score

        if score < C.SLEEP_SCORE_FLOOR:
            return SLEEP
        top = len(self.model_ids) - 1
        tier = round((score - C.SLEEP_SCORE_FLOOR)
                     / (1.0 - C.SLEEP_SCORE_FLOOR) * top)
        choice = self.model_ids[max(0, min(top, tier))]
        choice = self._descent_cap(choice)
        return self._overnight_ceiling(soc, day, hour, forecast, choice)

    # ── Energy availability Score (Equations 4.1-4.5) ────────────────────────

    def _score(self, soc, day, hour, irradiance, forecast):
        h_soc = _clip((soc - self.min_soc_wh) / (self.battery_wh - self.min_soc_wh))

        sunrise, sunset = self._sun_times(day)
        if hour >= sunset:
            daylight = 0.0
        elif hour < sunrise:
            daylight = sunset - sunrise
        else:
            daylight = sunset - hour
        h_sun = _clip(daylight / C.DAYLIGHT_NORMALIZER_H)

        h_now = _clip(irradiance / C.IRRADIANCE_NORMALIZER_WM2)

        # Forecast charge against 24 h at the current model's drain
        median = self.model_ids[len(self.model_ids) // 2]
        reference = self.drain_wh[self.last_model or median]
        h_fcst = _clip(sum(self.charge_wh(g) for g in forecast) / (reference * 24.0))

        return _clip(self.w_soc * h_soc + self.w_sun * h_sun
                     + self.w_now * h_now + self.w_fcst * h_fcst)

    # ── Constraints ──────────────────────────────────────────────────────────

    def _descent_cap(self, choice):
        """Limit a downward step; upward steps are unrestricted."""
        if self.last_model is None:
            return choice
        previous = self.model_ids.index(self.last_model)
        target = self.model_ids.index(choice)
        if target >= previous:
            return choice
        for i in range(previous - 1, target - 1, -1):
            drop = self.accuracy[self.last_model] - self.accuracy[self.model_ids[i]]
            if drop <= C.K_DESCENT:
                return self.model_ids[i]
        return self.model_ids[previous - 1]

    def _overnight_ceiling(self, soc, day, hour, forecast, choice):
        """After sunset and before sunrise, cap at what lasts until sunrise."""
        sunrise, sunset = self._sun_times(day)
        if sunrise <= hour < sunset:
            return choice
        if hour < sunrise:
            hours = math.ceil(sunrise - hour)
        else:
            next_sunrise, _ = self._sun_times(day + timedelta(days=1))
            hours = math.ceil((24.0 - hour) + next_sunrise)
        hours = max(1, hours)

        charge = 0.0
        for g in forecast[:hours]:
            charge += self.charge_wh(g)
        for i in range(len(self.model_ids) - 1, -1, -1):
            if soc + charge - self.drain_wh[self.model_ids[i]] * hours >= self.min_soc_wh:
                return self.model_ids[min(i, self.model_ids.index(choice))]
        return SLEEP

    def _sun_times(self, day):
        """(sunrise, sunset) in hours, from the solar declination formula."""
        if day not in self._sun_cache:
            n = day.timetuple().tm_yday
            declination = math.radians(
                23.45 * math.sin(math.radians(360.0 / 365.0 * (n - 81))))
            cos_angle = -math.tan(math.radians(C.LATITUDE)) * math.tan(declination)
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))
            self._sun_cache[day] = (12.0 - angle / 15.0, 12.0 + angle / 15.0)
        return self._sun_cache[day]


def _clip(x):
    return max(0.0, min(1.0, x))
