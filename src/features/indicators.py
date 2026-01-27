import pandas as pd
import numpy as np
import logging

class FeatureEngineer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def add_moving_averages(self, windows=[20, 50, 200]):
        for window in windows:
            self.df[f'SMA_{window}'] = self.df['Close'].rolling(window=window).mean()
        return self.df

    def add_rsi(self, window=14):
        delta = self.df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        self.df['RSI'] = 100 - (100 / (1 + rs))
        return self.df

    def add_volatility(self, window=20):
        self.df['Log_Return'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
        self.df[f'Volatility_{window}'] = self.df['Log_Return'].rolling(window=window).std()
        return self.df

    def add_target(self):
        self.df['Target'] = (self.df['Close'].shift(-1) > self.df['Close']).astype(int)
        return self.df

    def generate_features(self):
        logging.info("Generating features...")
        self.add_moving_averages()
        self.add_rsi()
        self.add_volatility()
        self.add_target()
        
        original_len = len(self.df)
        self.df.dropna(inplace=True)
        logging.info(f"Features generated. Dropped {original_len - len(self.df)} rows due to NaNs.")
        
        return self.df

if __name__ == "__main__":
    dates = pd.date_range(start="2020-01-01", periods=300)
    data = pd.DataFrame(np.random.randn(300, 5) * 10 + 100, index=dates, columns=['Open', 'High', 'Low', 'Close', 'Volume'])
    
    fe = FeatureEngineer(data)
    df_features = fe.generate_features()
    print(df_features[['Close', 'SMA_20', 'RSI', 'Target']].head())
