import numpy as np

class HybridModel:
    def __init__(self, lstm_model, rf_model, lstm_weight=0.5):
        self.lstm_model = lstm_model
        self.rf_model = rf_model
        self.lstm_weight = lstm_weight

    def predict_proba(self, X_lstm, X_rf):
        lstm_prob = self.lstm_model.predict(X_lstm).flatten()
        rf_prob = self.rf_model.predict_proba(X_rf)
        
        if len(lstm_prob) != len(rf_prob):
            raise ValueError(f"Shape mismatch: LSTM {len(lstm_prob)} vs RF {len(rf_prob)}")
            
        hybrid_prob = (lstm_prob * self.lstm_weight) + (rf_prob * (1 - self.lstm_weight))
        return hybrid_prob

    def predict(self, X_lstm, X_rf, threshold=0.5):
        probs = self.predict_proba(X_lstm, X_rf)
        return (probs > threshold).astype(int)
