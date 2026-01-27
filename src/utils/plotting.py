import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

def plot_training_history(history, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(history.history['loss'], label='Train Loss')
    ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_title('Model Loss')
    ax1.legend()
    
    ax2.plot(history.history['accuracy'], label='Train Acc')
    ax2.plot(history.history['val_accuracy'], label='Val Acc')
    ax2.set_title('Model Accuracy')
    ax2.legend()
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_cumulative_returns(y_true, y_pred, returns, title="Strategy ROI", save_path=None, cost_per_trade=0.0005):
    df = pd.DataFrame({'Target': y_true, 'Pred': y_pred, 'Return': returns})
    
    df['Strategy_Return'] = (df['Pred'] * df['Return']) - (df['Pred'] * cost_per_trade)
    
    df['Cum_Hold'] = (1 + df['Return']).cumprod()
    df['Cum_Strategy'] = (1 + df['Strategy_Return']).cumprod()
    
    plt.figure(figsize=(10, 6))
    plt.plot(df['Cum_Hold'], label='Buy & Hold')
    plt.plot(df['Cum_Strategy'], label=f'Model Strategy (Cost={cost_per_trade*100}%)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
    plt.close()
