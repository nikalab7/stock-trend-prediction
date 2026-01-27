import sys
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(str(Path(__file__).parent.parent))

from src.models.lstm import LSTMModel
from src.models.rf import RFModel
from src.models.hybrid import HybridModel
from src.utils.plotting import plot_training_history, plot_confusion_matrix, plot_cumulative_returns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_sequences(X, y, time_steps=60):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps - 1]) 
    return np.array(Xs), np.array(ys)

def main():
    data_path = Path("data/processed.csv")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    if not data_path.exists():
        logging.error("Data not found. Run make_dataset.py first.")
        return

    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    
    feature_cols = [c for c in df.columns if c not in ['Target', 'Open', 'High', 'Low', 'Close', 'Volume', 'Log_Return']]
    logging.info(f"Features: {feature_cols}")
    
    X = df[feature_cols].values
    y = df['Target'].values
    returns = df['Log_Return'].values 
    
    train_size = int(len(df) * 0.8)
    X_train_full = X[:train_size]
    y_train_full = y[:train_size]
    X_test_full = X[train_size:]
    y_test_full = y[train_size:]
    returns_test_full = returns[train_size:]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_full)
    X_test_scaled = scaler.transform(X_test_full)
    
    TIME_STEPS = 60
    
    X_train_lstm, y_train_lstm = create_sequences(X_train_scaled, y_train_full, TIME_STEPS)
    X_test_lstm, y_test_lstm = create_sequences(X_test_scaled, y_test_full, TIME_STEPS)
    
    logging.info(f"Train LSTM shape: {X_train_lstm.shape}")
    logging.info(f"Test LSTM shape: {X_test_lstm.shape}")

    X_train_rf = np.array([X_train_scaled[i + TIME_STEPS - 1] for i in range(len(X_train_scaled) - TIME_STEPS)])
    y_train_rf = np.array([y_train_full[i + TIME_STEPS - 1] for i in range(len(y_train_full) - TIME_STEPS)])
    
    X_test_rf = np.array([X_test_scaled[i + TIME_STEPS - 1] for i in range(len(X_test_scaled) - TIME_STEPS)])
    y_test_rf = np.array([y_test_full[i + TIME_STEPS - 1] for i in range(len(y_test_full) - TIME_STEPS)])
    
    valid_indices = range(len(y_test_full) - TIME_STEPS - 1)
    
    X_test_lstm = X_test_lstm[valid_indices]
    X_test_rf = X_test_rf[valid_indices]
    y_test_rf = y_test_rf[valid_indices]
    y_test_lstm = y_test_lstm[valid_indices]
    
    returns_test_roi = np.array([returns_test_full[i + TIME_STEPS] for i in valid_indices])
    
    logging.info(f"Final Test set size: {len(valid_indices)}")

    baseline_acc = max(y_test_rf.mean(), 1 - y_test_rf.mean())
    logging.info(f"Baseline Accuracy (Majority Class): {baseline_acc:.4f}")
    
    prev_returns = np.array([returns_test_full[i + TIME_STEPS - 1] for i in valid_indices])
    persistence_preds = (prev_returns > 0).astype(int)
    persistence_acc = accuracy_score(y_test_rf, persistence_preds)
    logging.info(f"Baseline Accuracy (Persistence): {persistence_acc:.4f}")
    
    logging.info("Training LSTM...")
    
    lstm = LSTMModel(input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2]))
    history = lstm.train(X_train_lstm, y_train_lstm, X_test_lstm, y_test_lstm, epochs=20)
    plot_training_history(history, save_path=results_dir / "lstm_history.png")
    
    logging.info("Training Random Forest...")
    rf = RFModel()
    rf.train(X_train_rf, y_train_rf)
    acc_rf, report_rf = rf.evaluate(X_test_rf, y_test_rf)
    logging.info(f"RF Accuracy: {acc_rf:.4f}")
    
    logging.info("Evaluating Hybrid Model...")
    hybrid = HybridModel(lstm, rf, lstm_weight=0.5)
    y_pred = hybrid.predict(X_test_lstm, X_test_rf)
    
    acc_hybrid = accuracy_score(y_test_rf, y_pred)
    logging.info(f"Hybrid Accuracy: {acc_hybrid:.4f}")
    logging.info("Hybrid Report:\n" + classification_report(y_test_rf, y_pred))
    
    plot_confusion_matrix(y_test_rf, y_pred, title="Hybrid Confusion Matrix", save_path=results_dir / "confusion_matrix.png")
    
    plot_cumulative_returns(y_test_rf, y_pred, returns_test_roi, save_path=results_dir / "roi_curve.png")
    
    logging.info("Pipeline completed. Results saved.")

if __name__ == "__main__":
    main()
