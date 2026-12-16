import numpy as np
import pandas as pd
import req

from req import BollingerBands
from req import StochasticSlow
from abc import ABC, abstractmethod

class FunctionalArchitecture(ABC):
    
    
    def __init__(self, data: pd.DataFrame, data_ha: pd.DataFrame=None, configs: dict=None):
        
        super().__init__()
        self.data = data
        self.config = {
            **DEFAULT_CONFIG,
            **(configs or {})
        }

        self.data_HA = data_ha
        
    @abstractmethod
    def calculate_all(self):
        """
        calculate all returns the final data
        """
        
        return self

DEFAULT_CONFIG = {
    "SmaSlow": 50,
    "SmaFast": 8,
    "npRtol": 0.001,
    "npAtol": 0.0001,

    "rsi_ma_period": 14,
    "rsi_period": 16,
    "adx_period": 14,
    "cci_period": 20,
    "ema_period": 50,

    "psar_start": 0.02,
    "psar_increment": 0.02,
    "psar_maximum": 0.2,

    "bb_length": 20,
    "bb_mult": 2.0,
    "bb_direction": 0,

    "occ_ma_type": "SMMA",
    "occ_ma_len": 8,
    "consecutiveBarsUp": 3,
    "consecutiveBarsDown": 3,
    "occ_delay_offset": 0,
    "occ_trade_type": "BOTH",

    "adx_trend_strength": 20,
    "volume_sma_period": 20,
    "sma_long_period": 200,
    "ema_short_period": 21,

    "stoch_length": 14,
    "stoch_overbought": 80,
    "stoch_oversold": 20,
    "stoch_smoothK": 3,
    "stoch_smoothD": 3,
    "fast_len" : 12,
    "slow_len" : 26,
    "signal_len" : 9,    
    "cci_cross_level": 100,
}

class CandleCalculation(FunctionalArchitecture):
    
    
    def __init__(self, data: pd.DataFrame, data_ha: pd.DataFrame=None, configs: dict=None):
        
        super().__init__(data, data_ha, configs)
        self.rtol = self.config.get("npRtol", 1e-5)
        self.atol = self.config.get("npAtol", 1e-8)

    # --------------------------------------------------
    # 1. CANDLE GEOMETRY
    # --------------------------------------------------

    def geometry_calculate(self):

        # Current candle body
        self.body = abs(
            self.data["Close"] - self.data["Open"]
        )

        self.body_safe = self.body.replace(0, 1e-6)

        # Previous candle body
        self.prev_body = abs(
            self.data["Close"].shift(1)
            - self.data["Open"].shift(1)
        )

        self.prev_body_safe = self.prev_body.replace(0, 1e-6)

        # Candle size relative to total range
        self.body_size = (
            self.body_safe >
            0.3 * (self.data["High"] - self.data["Low"])
        )

        # Current candle wicks
        self.lower_wick = (
            np.minimum(
                self.data["Open"],
                self.data["Close"]
            ) - self.data["Low"]
        )

        self.upper_wick = (
            self.data["High"] -
            np.maximum(
                self.data["Open"],
                self.data["Close"]
            )
        )

        # Previous candle wicks
        self.upper_wick_prev = (
            self.data["High"].shift(1)
            - np.maximum(
                self.data["Open"].shift(1),
                self.data["Close"].shift(1)
            )
        )

        self.lower_wick_prev = (
            np.minimum(
                self.data["Open"].shift(1),
                self.data["Close"].shift(1)
            ) - self.data["Low"].shift(1)
        )

        # Current candle equality conditions
        self.isopen_closeto_close = np.isclose(
            self.data["Open"],
            self.data["Close"],
            rtol=self.rtol,
            atol=self.atol
        )

        self.isopen_closeto_high = np.isclose(
            self.data["High"],
            self.data["Open"],
            rtol=self.rtol,
            atol=self.atol
        )

        self.isopen_closeto_low = np.isclose(
            self.data["Open"],
            self.data["Low"],
            rtol=self.rtol,
            atol=self.atol
        )

        self.isclose_closeto_high = np.isclose(
            self.data["High"],
            self.data["Close"],
            rtol=self.rtol,
            atol=self.atol
        )

        self.isclose_closeto_low = np.isclose(
            self.data["Close"],
            self.data["Low"],
            rtol=self.rtol,
            atol=self.atol
        )

        # Heikin Ashi equality
        if self.data_HA is not None:
            self.isopen_closeto_close_ha = np.isclose(
                self.data_HA["Open"],
                self.data_HA["Close"],
                rtol=self.rtol,
                atol=self.atol
            )

        # Wick equality
        self.lower_upper_equal = np.isclose(
            self.lower_wick,
            self.upper_wick,
            rtol=0.005,
            atol=self.atol
        )

        # Previous candle low comparison
        self.low_iscloseto_prev_low = np.isclose(
            self.data["Low"],
            self.data["Low"].shift(1),
            rtol=self.rtol,
            atol=self.atol
        )

    # --------------------------------------------------
    # 2. CANDLE RATIOS
    # --------------------------------------------------

    def ratios_calculate(self):

        # Current candle wick/body ratios
        self.lowerdistance = (
            self.lower_wick / self.body_safe
        )

        self.upperdistance = (
            self.upper_wick / self.body_safe
        )

        self.compare_lowerwick_body_ratio = (
            self.lower_wick / self.body_safe
        )

        self.curr_upper_ratio = (
            self.upper_wick / self.body_safe
        )

        self.curr_lower_ratio = (
            self.lower_wick / self.body_safe
        )

        # Previous candle midpoint
        self.prev_mid = (
            self.data["Open"].shift(1)
            + self.data["Close"].shift(1)
        ) / 2

        # Previous candle wick/body ratios
        self.prev_upper_ratio = (
            self.upper_wick_prev / self.prev_body_safe
        )

        self.prev_lower_ratio = (
            self.lower_wick_prev / self.prev_body_safe
        )

    # --------------------------------------------------
    # 3. CANDLE RELATIONSHIPS
    # --------------------------------------------------

    def relation_calculate(self):

        prev_high = self.data["High"].shift(1)
        prev_low = self.data["Low"].shift(1)
        prev_open = self.data["Open"].shift(1)
        prev_close = self.data["Close"].shift(1)

        curr_open = self.data["Open"]
        curr_close = self.data["Close"]

        curr_high = self.data["High"]
        curr_low = self.data["Low"]

        # Body engulfing
        self.body_engulfing_bullish = (
            (curr_open < prev_close)
            & (curr_close > prev_open)
        )

        self.body_engulfing_bearish = (
            (curr_open > prev_close)
            & (curr_close < prev_open)
        )

        # Full candle containment
        self.full_containment = (
            (curr_high <= prev_high)
            & (curr_low >= prev_low)
        )

        # Previous high relationships
        self.high_iscloseto_prevhigh = np.isclose(
            curr_high,
            prev_high,
            rtol=self.rtol,
            atol=self.atol
        )

        self.open_iscloseto_perv_high = (
            curr_open >= prev_high
        )

        # Previous candle midpoint relationships
        self.close_above_prev_mid = (
            curr_close > self.prev_mid
        )

        self.close_under_prev_mid = (
            curr_close < self.prev_mid
        )

        # Open/close relationships with previous candle
        self.prev_close_morethan_open = (
            curr_open < prev_close
        )

        self.prev_open_morethan_close = (
            curr_close < prev_open
        )

        self.prev_close_lessthan_open = (
            curr_open > prev_close
        )

        self.prev_open_lessthan_close = (
            curr_close > prev_open
        )

        # Previous low relationship
        self.perv_low_morethan_open = (
            curr_open <= prev_low
        )

        # Previous high / current low equality
        self.is_low_closeto_prev_high = np.isclose(
            prev_high,
            curr_low,
            rtol=self.rtol,
            atol=self.atol
        )
    
    # --------------------------------------------------
    # 4. CANDLE DIRECTION
    # --------------------------------------------------

    def direction_calculate(self):

        prev_open = self.data["Open"].shift(1)
        prev_close = self.data["Close"].shift(1)

        curr_open = self.data["Open"]
        curr_close = self.data["Close"]

        self.prev_bearish = (
            prev_close < prev_open
        )

        self.prev_bullish = (
            prev_close > prev_open
        )

        self.curr_bullish = (
            curr_close > curr_open
        )

        self.curr_bearish = (
            curr_close < curr_open
        )

    # --------------------------------------------------
    # 5. EXECUTE ALL CALCULATIONS
    # --------------------------------------------------

    def calculate_all(self):

        self.geometry_calculate()
        self.ratios_calculate()
        self.relation_calculate()
        self.direction_calculate()

        return self


class IndicatorOcillatorCalculation(FunctionalArchitecture):

    def __init__(self, data: pd.DataFrame, data_ha: pd.DataFrame=None, configs: dict=None):
        
        super().__init__(data, data_ha, configs)
        self.ha_instance = req.HeikinAshi()
        self.ichimoku_instance = req.IchimokuCloud()
        self.ma_instance = req.MovingAverages()        
        self.cci_period = self.config["cci_period"]
         
        
    # --------------------------------------------------
    # 1. INDICATORS
    # --------------------------------------------------

    def indicator_calculate(self):

        # Initialize indicator classes


        # Heikin Ashi
        self.data_HA = self.ha_instance.calculate(
            self.data,
            n_digits=6
        )

        # Ichimoku
        self.ichimoku = self.ichimoku_instance.calculate(
            self.data_HA
        )

        self.ichimoku_resist = self.ichimoku_instance.calculate(
            self.data_HA,
            medium_period=103
        )

        self.ichimoku_resist_cross = (
            self.ichimoku_resist["Kijun_Sen"]
        )

        # Moving averages
        self.smaslow = self.ma_instance.simple_moving_average(
            self.data["Close"],
            self.config["SmaSlow"]
        )

        self.smafast = self.ma_instance.simple_moving_average(
            self.data["Close"],
            self.config["SmaFast"]
        )

        # MAMA
        self.mama = self.ma_instance.compute_mama_condition(
            self.data_HA["Close"]
        )

        # RSI
        rsi_instance = req.RSI(
            period=self.config["rsi_period"]
        )

        self.rsi = rsi_instance.calculate(
            self.data_HA
        )

        self.rsi_ma = rsi_instance.add_smoothing_ma(
            sma_period=self.config["rsi_ma_period"]
        )

        # ADX
        adx_period = self.config["adx_period"]

        adx_instance = req.ADX(
            period=adx_period
        )

        self.adx_results = adx_instance.calculate(
            self.data
        )

        self.adx = self.adx_results[
            f"ADX_{adx_period}"
        ]

        self.plus_di = self.adx_results[
            f"+DI_{adx_period}"
        ]

        self.minus_di = self.adx_results[
            f"-DI_{adx_period}"
        ]

        return self

    # --------------------------------------------------
    # 2. OSCILLATORS
    # --------------------------------------------------

    def ocillator_calculate(self):

        # CCI
        price = self.data_HA["Close"] 

        sma_price = price.rolling(
            window=self.cci_period
        ).mean()

        mean_abs_dev = price.rolling(
            window=self.cci_period
        ).apply(
            lambda x: np.abs(x - np.mean(x)).mean(),
            raw=True
        )

        self.cci = (
            (price - sma_price)
            / (0.015 * mean_abs_dev)
        )

        self.cci = self.cci.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # EMA
        self.ema50 = self.data["Close"].ewm(
            span=self.config["ema_period"],
            adjust=False
        ).mean()

        self.ema21 = self.data["Close"].ewm(
            span=self.config["ema_short_period"],
            adjust=False
        ).mean()

        # MACD


        ema_fast = self.data["Close"].ewm(
            span=self.config["fast_len"],
            adjust=False
        ).mean()

        ema_slow = self.data["Close"].ewm(
            span=self.config["slow_len"],
            adjust=False
        ).mean()

        self.macd_line = ema_fast - ema_slow

        self.signal_line = self.macd_line.ewm(
            span=self.config["signal_len"],
            adjust=False
        ).mean()

        self.histogram = (
            self.macd_line - self.signal_line
        )

        # Volume SMA
        volume = self.data["volume"] if "volume" in self.data.columns else self.data["Volume"]
        self.volume_sma = volume.rolling(
            window=self.config["volume_sma_period"]
        ).mean()

        # SMA 200
        self.sma200 = self.data["Close"].rolling(
            window=self.config["sma_long_period"]
        ).mean()

        # Bollinger Bands
        self.bollinger_bands = BollingerBands.calculate(
            self.data["Close"],
            window=self.config["bb_length"],
            num_std=self.config["bb_mult"]
        )
        self.stochastic = StochasticSlow.calculate(
            self.data,
            length=self.config["stoch_length"],
            smoothK=self.config["stoch_smoothK"],
            smoothD=self.config["stoch_smoothD"]
        )
        self.bb_upper = self.bollinger_bands[
            "Upper Band"
        ]

        self.bb_lower = self.bollinger_bands[
            "Lower Band"
        ]

        self.bb_basis = self.bollinger_bands[
            "SMA"
        ]

        # Stochastic Slow


        self.stoch_k = self.stochastic[
            "stoch_k"
        ]

        self.stoch_d = self.stochastic[
            "stoch_d"
        ]

        return self

    # --------------------------------------------------
    # 3. EXECUTE ALL INDICATOR CALCULATIONS
    # --------------------------------------------------

    def calculate_all(self):

        self.indicator_calculate()
        self.ocillator_calculate()
        return self
        


class TrendCalculator(FunctionalArchitecture):

    def __init__(self,  indicators=None):
        
        super().__init__()
        if indicators is None:
            raise ValueError("indicators must be provided to TrendCalculator")

        if data_ha is None:
            data_ha = indicators.data_HA

        
        self.indicators = indicators
        self.smaslow = self.indicators.smaslow
        self.smafast = self.indicators.smafast
        self.df = pd.DataFrame(
            index=self.data_HA.index
        )


    # --------------------------------------------------
    # 1. TREND CALCULATIONS
    # --------------------------------------------------

    def trend_direction(self):

        self.downtrend = (
            self.data["Close"].shift(1)
            < self.smaslow
        )

        self.uptrend = (
            self.data["Close"].shift(1)
            > self.smaslow
        )

    def volume_condition(self):
        # --------------------------------------------------
        # Volume conditions
        # --------------------------------------------------

        volume = (
            self.data["volume"]
            if "volume" in self.data.columns
            else self.data["Volume"]
        )

        self.volume_spike = (
            volume
            > volume.rolling(5).mean()
        )

        self.volume_spike_prev = (
            volume.shift(1)
            > volume.rolling(5).mean().shift(1)
        )

    def candle_midpoint(self):
        # --------------------------------------------------
        # Candle midpoint
        # --------------------------------------------------

        self.df["avg_candle"] = (
            self.data["High"] + self.data["Low"]
        ) / 2

    def candle_colors(self):
        # --------------------------------------------------
        # Candle colors
        # --------------------------------------------------

        self.df["COLOR_HA"] = np.where(
            self.data_HA["Close"] > self.data_HA["Open"],
            1,
            0
        )

        self.df["COLOR"] = np.where(
            self.data["Close"] > self.data["Open"],
            1,
            0
        )

    def Consecutive_bullish_candles(self):
        # --------------------------------------------------
        # Consecutive bullish candles
        # --------------------------------------------------

        bars_up = self.config["consecutiveBarsUp"]

        self.in_uptrend = pd.Series(
            True,
            index=self.data.index
        )

        for i in range(1, bars_up + 1):

            self.in_uptrend &= (
                self.df["COLOR"].shift(i) == 1
            )


    def Consecutive_bearish_candles(self):
        # --------------------------------------------------
        # Consecutive bearish candles
        # --------------------------------------------------        
        bars_down = self.config["consecutiveBarsDown"]

        self.in_downtrend = pd.Series(
            True,
            index=self.data.index
        )

        for i in range(1, bars_down + 1):

            self.in_downtrend &= (
                self.df["COLOR"].shift(i) == 0
            )

    # --------------------------------------------------
    # Moving average cross
    # --------------------------------------------------
    def moving_average_cross(self):
        self.ma_cross = (
            self.smafast >= self.smaslow
        )

    def calculate_all(self):

        self.trend_direction()
        self.volume_condition()
        self.candle_midpoint()
        self.candle_colors()
        self.Consecutive_bullish_candles()
        self.Consecutive_bearish_candles()
        self.moving_average_cross()

        return self

    def trend_calculate(self):
        return self.calculate_all()


class ProcessData:

    def __init__(self, data: pd.DataFrame, configs=None):

        self.data = data

        self.config = {
            **DEFAULT_CONFIG,
            **(configs or {})
        }

        self.indicators = None
        self.trends = None

        self.data_HA = None

    # --------------------------------------------------
    # 1. INDICATOR CALCULATION
    # --------------------------------------------------

    def indicator_calculation(self):

        self.indicators = IndicatorOcillatorCalculation(
            data=self.data,
            configs=self.config
        ).calculate_all()

        self.data_HA = self.indicators.data_HA

        return self.indicators

    # --------------------------------------------------
    # 2. TREND CALCULATION
    # --------------------------------------------------

    def trend_rules(self):

        if self.indicators is None:
            self.indicator_calculation()

        self.trends = TrendCalculator(
            data=self.data,
            data_ha=self.data_HA,
            indicators=self.indicators,
            configs=self.config
        ).calculate_all()

        return self.trends

    # --------------------------------------------------
    # 3. EXECUTE EVERYTHING
    # --------------------------------------------------

    def calculate_all(self):

        self.indicator_calculation()
        self.trend_rules()

        return self

    # --------------------------------------------------
    # 4. BACKWARD COMPATIBILITY
    # --------------------------------------------------

    def data_calculation(self):

        return self.indicator_calculation()

    # --------------------------------------------------
    # 5. ACCESS OLD ATTRIBUTES DIRECTLY
    # --------------------------------------------------

    def __getattr__(self, name):

        indicators = self.__dict__.get("indicators")

        if indicators is not None and hasattr(indicators, name):
            return getattr(indicators, name)

        trends = self.__dict__.get("trends")

        if trends is not None and hasattr(trends, name):
            return getattr(trends, name)

        raise AttributeError(
            f"{self.__class__.__name__} "
            f"has no attribute '{name}'"
        )
