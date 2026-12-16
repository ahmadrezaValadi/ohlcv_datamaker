import numpy as np
import pandas as pd
from decimal import Decimal, ROUND_DOWN
import math
from abc import ABC, abstractmethod
# ================= Helper Functions =================

def calculate_rolling_mean(data: pd.Series, window: int) -> pd.Series:
    """
    Calculate the rolling mean of a data series over a specified window.

    Args:
        data (pd.Series): The input data series.
        window (int): The number of periods to use for computing the mean.

    Returns:
        pd.Series: The rolling mean values.
    """
    return data.rolling(window=window).mean()

def calculate_rolling_std(data: pd.Series, window: int) -> pd.Series:
    """
    Calculate the rolling standard deviation of a data series.

    Args:
        data (pd.Series): The input data series.
        window (int): The number of periods to use for computing the standard deviation.

    Returns:
        pd.Series: The rolling standard deviation values.
    """
    return data.rolling(window=window).std()

def calculate_rolling_max(data: pd.Series, window: int) -> pd.Series:
    """
    Calculate the rolling maximum of a data series.

    Args:
        data (pd.Series): The input data series.
        window (int): The period over which to compute the maximum.

    Returns:
        pd.Series: The rolling maximum values.
    """
    return data.rolling(window=window).max()

def calculate_rolling_min(data: pd.Series, window: int) -> pd.Series:
    """
    Calculate the rolling minimum of a data series.

    Args:
        data (pd.Series): The input data series.
        window (int): The period over which to compute the minimum.

    Returns:
        pd.Series: The rolling minimum values.
    """
    return data.rolling(window=window).min()

def custom_round_down(number: float, n_digits: int = 3) -> float:
    """
    Round a number downward while retaining a specified number of significant digits.
    
    Args:
        number (float): The number to round.
        n_digits (int): The number of significant digits to keep.
    
    Returns:
        float: The rounded-down number.
    """
    if number == 0 or math.isnan(number):
        return number  # Return 0.0 or np.nan respectively
    d = Decimal(str(number))
    if d.is_zero():
        return 0.0
    exponent = d.adjusted()
    step = Decimal('10') ** (exponent - n_digits + 1)
    rounded_d = d.quantize(step, rounding=ROUND_DOWN)
    return float(rounded_d)

# ================= Technical Indicator Classes =================

class StrengthIndexes:
    """calculate strength indexes """
    @staticmethod
    def trend_strength_index(data:pd.Series,period:int):
        """
    Calculate the Trend Strength Index (TSI) as the rolling correlation 
    between closing prices and the bar index over the specified period.
    
    Parameters:
        prices (pd.Series): Time series of closing price data.
        period (int): Look-back period for calculating the rolling correlation.
        
    Returns:
        pd.Series: The TSI values.
    """
    # Create an integer "bar index" corresponding to each price
        bar_index = pd.Series(np.arange(len(data)), index=data.index)
    # Compute the rolling Pearson correlation between prices and bar_index
        tsi = data.rolling(window=period).corr(bar_index)
        return tsi

class MovingAverages:
    """
    Class for calculating moving averages.
    """
    @staticmethod
    def simple_moving_average(data: pd.Series, period: int) -> pd.Series:
        """
        Compute the simple moving average (SMA).

        Args:
            data (pd.Series): Price data.
            period (int): The period over which to calculate the SMA.

        Returns:
            pd.Series: The SMA of the given data.
        """
        return calculate_rolling_mean(data, period)

    @staticmethod
    def compute_mama_condition(source:pd.Series, length=40, mLength=40, accelFactor=True, pLength=20, exponential=True):
        """
    Compute the Momentum adjusted Moving Average (MaMA) condition.
    
    Parameters:
    - source (pd.Series): Price series (e.g., closing prices).
    - length (int): Moving average length, default 55.
    - mLength (int): Momentum length, default 34.
    - accelFactor (bool): Include acceleration factor, default True.
    - pLength (int): Probability length, default 13.
    - exponential (bool): Use EMA (True) or SMA (False), default True.
    
    Returns:
    - np.ndarray: Array with 1 where source > MaMA (green), 0 where source <= MaMA (red).
    """
    # Calculate momentum: source - source[mLength]
        momentum = source - source.shift(mLength)
    
    # Calculate acceleration: momentum - momentum[mLength]
        acceleration = momentum - momentum.shift(mLength)
    
    # Calculate probability: proportion of price increases over pLength bars
        probability = (source.diff() > 0).rolling(pLength).mean()
    
    # Calculate adjusted source based on accelFactor
        if accelFactor:
            adjustedSource = source + (momentum + 0.5 * acceleration) * probability
        else:
            adjustedSource = source + momentum * probability
    
    # Calculate MaMA: EMA or SMA of adjustedSource
        if exponential:
            MaMA = adjustedSource.ewm(span=length, adjust=False).mean()
        else:
            MaMA = adjustedSource.rolling(length).mean()
    
    # Determine condition: 1 where source > MaMA (green), 0 otherwise (red)
        condition = np.where(source > MaMA, 1, 0)
    
        return condition

class BollingerBands:
    """
    Class for computing Bollinger Bands, a popular technical indicator.
    """
    @staticmethod
    def calculate(data: pd.Series, window: int = 20, num_std: int = 2) -> pd.DataFrame:
        """
        Calculate Bollinger Bands (SMA, Upper Band, Lower Band).

        Args:
            data (pd.Series): Price data.
            window (int, optional): Rolling window period. Defaults to 20.
            num_std (int, optional): Number of standard deviations for the bands. Defaults to 2.
        
        Returns:
            pd.DataFrame: DataFrame with columns 'SMA', 'Upper Band', and 'Lower Band'.
        """
        sma = calculate_rolling_mean(data, window)
        std = calculate_rolling_std(data, window)
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)

        return pd.DataFrame({
    'SMA': sma,
    'Upper Band': upper_band,
    'Lower Band': lower_band
})


    @staticmethod
    def calculate_with_custom_rounding(data: pd.Series, window: int = 20, num_std: int = 2) -> pd.DataFrame:
        """
        Calculate Bollinger Bands with custom rounding applied to the band values.

        Args:
            data (pd.Series): Price data.
            window (int, optional): Rolling window period. Defaults to 20.
            num_std (int, optional): Number of standard deviations for the bands. Defaults to 2.
        
        Returns:
            pd.DataFrame: DataFrame with columns 'SMA', 'Upper Band', and 'Lower Band', rounded down.
        """
        sma = calculate_rolling_mean(data, window)
        std = calculate_rolling_std(data, window)
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)

        # Apply custom rounding to the bands
        upper_band = upper_band.apply(custom_round_down)
        lower_band = lower_band.apply(custom_round_down)

        return pd.DataFrame({
    'SMA': sma,
    'Upper Band': upper_band,
    'Lower Band': lower_band
})
class StochasticSlow:
    """
    Class for calculating Slow Stochastic Oscillator
    """
    @staticmethod
    def calculate(data: pd.DataFrame, length: int = 14, smoothK: int = 3, smoothD: int = 3) -> pd.DataFrame:
        """
        Calculate Slow Stochastic Oscillator (%K and %D)
        
        Args:
            data (pd.DataFrame): DataFrame with 'High', 'Low', and 'Close' columns
            length (int): Lookback period for %K calculation
            smoothK (int): Smoothing period for %K
            smoothD (int): Smoothing period for %D
            
        Returns:
            pd.DataFrame: DataFrame with 'stoch_k' and 'stoch_d' columns
        """
        # Calculate %K
        low_min = data['Low'].rolling(window=length).min()
        high_max = data['High'].rolling(window=length).max()
        
        stoch_k = 100 * (data['Close'] - low_min) / (high_max - low_min)
        
        # Smooth %K to get Slow Stochastic
        stoch_k_slow = stoch_k.rolling(window=smoothK).mean()
        stoch_d_slow = stoch_k_slow.rolling(window=smoothD).mean()
        
        return pd.DataFrame({
            'stoch_k': stoch_k_slow,
            'stoch_d': stoch_d_slow
        })

class HeikinAshi:
    """
    Class for generating Heikin-Ashi candlestick data based on OHLC input.
    """
    @staticmethod
    def calculate(data: pd.DataFrame, n_digits: int = 3) -> pd.DataFrame:
        """
        Calculate Heikin-Ashi candles.

        For Heikin-Ashi:
            - Close: Average of Open, High, Low, and Close.
            - Open: Average of previous Heikin-Ashi open and previous Heikin-Ashi close.
            - High: Maximum among High, Heikin-Ashi open, and Heikin-Ashi close.
            - Low: Minimum among Low, Heikin-Ashi open, and Heikin-Ashi close.

        Args:
            data (pd.DataFrame): DataFrame with columns 'Open', 'High', 'Low', and 'Close'.
            n_digits (int, optional): Decimal digits for rounding the result. Defaults to 3.

        Returns:
            pd.DataFrame: DataFrame containing the Heikin-Ashi candlestick data.
        """
        ha_close = (data['Open'] + data['High'] + data['Low'] + data['Close']) / 4
        # Initialize the Haikin-Ashi open with the average of the first open and close
        ha_open = [(data['Open'].iloc[0] + data['Close'].iloc[0]) / 2]
        # Compute subsequent Heikin-Ashi open values
        for close in ha_close[:-1]:
            ha_open.append((ha_open[-1] + close) / 2)
        ha_open = np.array(ha_open)

        # Determine the high and low by looking at all OHLC and Heikin-Ashi values
        elements = np.vstack((data['High'], data['Low'], ha_open, ha_close))
        ha_high = elements.max(axis=0)
        ha_low = elements.min(axis=0)

        return pd.DataFrame({
            'Open': np.round(ha_open, n_digits),
            'High': np.round(ha_high, n_digits),
            'Low': np.round(ha_low, n_digits),
            'Close': np.round(ha_close, n_digits)
        })

class IchimokuCloud:
    """
    Class for calculating Ichimoku Cloud indicators for technical analysis.
    """
    @staticmethod
    def calculate(data: pd.DataFrame, short_period: int = 9, medium_period: int = 26, long_period: int = 52) -> pd.DataFrame:
        """
        Compute Ichimoku Cloud components:
            - Tenkan_Sen: (Highest High + Lowest Low) / 2 over the short period.
            - Kijun_Sen: (Highest High + Lowest Low) / 2 over the medium period.
            - Span_A: (Tenkan_Sen + Kijun_Sen) / 2 shifted forward by medium_period.
            - Span_B: (Highest High + Lowest Low) / 2 over the long period shifted forward by medium_period.
            - Chikou_Span: Closing price shifted backward by medium_period.

        Args:
            data (pd.DataFrame): Data containing 'High', 'Low', and 'Close' columns.
            short_period (int, optional): Period for Tenkan_Sen. Defaults to 9.
            medium_period (int, optional): Period for Kijun_Sen and shifting. Defaults to 26.
            long_period (int, optional): Period for Span_B. Defaults to 52.

        Returns:
            pd.DataFrame: DataFrame with the Ichimoku Cloud indicators added.
        """
        data['Tenkan_Sen'] = (calculate_rolling_max(data['High'], short_period) +
                              calculate_rolling_min(data['Low'], short_period)) / 2

        data['Kijun_Sen'] = (calculate_rolling_max(data['High'], medium_period) +
                             calculate_rolling_min(data['Low'], medium_period)) / 2

        data['Span_A'] = ((data['Tenkan_Sen'] + data['Kijun_Sen']) / 2).shift(medium_period)
        data['Span_B'] = ((calculate_rolling_max(data['High'], long_period) +
                           calculate_rolling_min(data['Low'], long_period)) / 2).shift(medium_period)

        data['Chikou_Span'] = data['Close'].shift(medium_period)

        return data




class RSI:
    """Relative Strength Index Calculator with optional Moving Average smoothing."""

    def __init__(self, period: int = 14):
        self.period = period
        self.rsi_series = None

    def _calculate_gains_losses(self, close: pd.Series) -> (pd.Series):
        """
        SRP: Calculates the gains and losses from a series of closing prices.
        """
        delta = close.diff()
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        return pd.Series(gain), pd.Series(loss)

    def _wilder_smoothing(self, series: pd.Series) -> pd.Series:
        """
        SRP: Applies Wilder's smoothing (EMA) to a series.
        """
        return series.ewm(alpha=1 / self.period, adjust=False).mean()

    def _calculate_sma(self, series: pd.Series, sma_period: int) -> pd.Series:
        """
        SRP: Calculates a Simple Moving Average (SMA) on a given series.
        """
        return series.rolling(window=sma_period).mean()

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        OCP: Orchestrates the core RSI calculation.
        """
        close = data['Close']
        gains, losses = self._calculate_gains_losses(close)

        avg_gain = self._wilder_smoothing(gains)
        avg_loss = self._wilder_smoothing(losses)
        
        avg_loss_safe = avg_loss.replace(0, np.nan)
        rs = avg_gain / avg_loss_safe
        
        rsi = 100 - (100 / (1 + rs))
        self.rsi_series = rsi
        return pd.Series(rsi, name=f'RSI')

    def add_smoothing_ma(self, sma_period: int) -> pd.Series:
        """
        OCP: Adds an SMA to the existing RSI series.
        """
        if self.rsi_series is None:
            raise ValueError("RSI must be calculated first.")
        
        smoothing_ma = self._calculate_sma(self.rsi_series, sma_period)
        return pd.Series(smoothing_ma, name=f'RSI_SMA')





class ADX:
    """Average Directional Index Calculator (Wilder's smoothing)."""

    def __init__(self, period: int = 14):
        self.period = period

    def _calculate_tr(self, data: pd.DataFrame) -> pd.Series:
        """Calculates the True Range (TR)."""
        high, low, close = data['High'], data['Low'], data['Close']
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    def _calculate_dm(self, data: pd.DataFrame) -> (pd.Series):
        """Calculates the positive and negative directional movement (+DM, -DM)."""
        high, low = data['High'], data['Low']
        up_move = high.diff()
        down_move = low.shift() - low
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        return pd.Series(plus_dm), pd.Series(minus_dm)

    def _wilder_smoothing(self, series: pd.Series) -> pd.Series:
        """Applies Wilder's smoothing (EMA) to a series."""
        return series.ewm(alpha=1/self.period, adjust=False).mean()

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculates the ADX, +DI, and -DI."""
        plus_dm, minus_dm = self._calculate_dm(data)
        tr = self._calculate_tr(data)

        atr = self._wilder_smoothing(tr)
        smoothed_plus_dm = self._wilder_smoothing(plus_dm)
        smoothed_minus_dm = self._wilder_smoothing(minus_dm)

        plus_di = 100 * (smoothed_plus_dm / atr)
        minus_di = 100 * (smoothed_minus_dm / atr)

        dx = (abs(plus_di - minus_di) / (plus_di + minus_di)).fillna(0) * 100
        adx = self._wilder_smoothing(dx)

        adx_df = pd.DataFrame({
            f'ADX_{self.period}': adx,
            f'+DI_{self.period}': plus_di,
            f'-DI_{self.period}': minus_di
        })

        return adx_df



if __name__ == "__main__":
    # Create a sample DataFrame with dummy OHLC data.
    # Replace this example data with your actual market data.
    data = {
        'Open':  [10.0, 10.5, 11.0, 10.8, 11.2],
        'High':  [10.5, 11.0, 11.2, 11.0, 11.5],
        'Low':   [9.5, 10.0, 10.8, 10.5, 11.0],
        'Close': [10.2, 10.8, 11.0, 10.7, 11.3]
    }
    df = pd.read_csv("Data/GRTUSDT.csv")

    # Calculate Bollinger Bands for the 'Close' prices.
   # bollinger_bands = BollingerBands.calculate(df['Close'], window=3, num_std=2)
   # print("Bollinger Bands:\n", bollinger_bands, "\n")

    # Calculate Bollinger Bands with custom rounding.
    #bollinger_bands_custom = BollingerBands.calculate_with_custom_rounding(df['Close'], window=3, num_std=2)
    #print("Bollinger Bands (Custom Rounded):\n", bollinger_bands_custom, "\n")

    # Calculate Heikin-Ashi candlestick values.
    #heikin_ashi = HeikinAshi.calculate(df, n_digits=3)
    #print("Heikin-Ashi Candlesticks:\n", heikin_ashi.tail(), "\n")
    tsi= StrengthIndexes.trend_strength_index(df["Close"],period=14)
    print(tsi.tail())
    # Calculate Ichimoku Cloud indicators.
    #ichimoku = IchimokuCloud.calculate(df)
    #print("Ichimoku Cloud:\n", ichimoku.tail(), "\n")
