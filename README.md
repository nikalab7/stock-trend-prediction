# Financial Market Trend Prediction (Hybrid LSTM + RF)

This project is a machine learning experiment to predict short-term stock market trends. I combined an LSTM model (for time-series patterns) with a Random Forest (for feature interactions) to see if it's possible to extract a consistent signal from standard technical indicators.

## Project Goal

The main objective was to build a realistic end-to-end pipeline. Many financial ML tutorials fall into the trap of data leakage or overfitting, showing impossible results like 80% accuracy. I wanted to build something that respects the constraints of real-world trading, focusing on correct methodology over inflated scores.

## Tech Stack

- **Python**: Core logic
- **TensorFlow/Keras**: LSTM model implementation
- **Scikit-Learn**: Random Forest and evaluation metrics
- **YFinance**: Historical data source (SPY ETF)
- **Pandas/Numpy**: Data processing

## Methodology

### 1. Data & Features
I used daily OHLCV data for the S&P 500 (SPY).
- **Trend**: Simple Moving Averages (20, 50, 200)
- **Momentum**: RSI (14-day)
- **Volatility**: Rolling standard deviation of returns
- **Target**: Predicting if tomorrow's Close > today's Close

### 2. Hybrid Model Approach
My hypothesis was that combining two different model architectures might improve stability:
- **LSTM**: Captures sequential dependencies (60-day window).
- **Random Forest**: Captures non-linear relationships in the current day's indicators.
- **Ensemble**: The final prediction is a weighted average of both models.

### 3. Preventing Data Leakage
I took specific steps to ensure the results were valid:
- **Strict Time-Split**: Training data is strictly from earlier dates than testing data. No random shuffling.
- **Feature Lagging**: All indicators are calculated using data available *before* the target prediction time.
- **Realistic Evaluation**: Return-on-Investment (ROI) calculations use the return realized *after* the prediction is made.

## Results and Analysis

The models achieved an accuracy of approximately **50-52%** on the test set.

While this might seem low compared to academic toy datasets, it is consistent with the Efficient Market Hypothesis. Standard technical indicators on daily timeframes are widely known, making the signal-to-noise ratio very low.

The Random Forest performed similarly to the LSTM, suggesting that for this specific feature set, the complexity of a deep learning model didn't provide a significant advantage over tree-based methods.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the main training pipeline:
   ```bash
   python src/train_pipeline.py
   ```
   This script will download the latest data, generate features, train the models, and save output plots to the `results/` folder.

## Future Improvements

To improve performance, I would look beyond price-volume data:
- **Sentiment Analysis**: Scraping financial news or social media to capture market sentiment.
- **Macro Factors**: Including interest rates or bond yields as features.
- **Higher Frequency**: Testing the pipeline on hourly or minute-level data.
