import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve
import numpy as np
import os
from fraud_detection import FraudPipeline

def save_visualizations():
    pipeline = FraudPipeline()
    if not pipeline.load():
        print("Training for visualization...")
        pipeline.run(save=True)

    # Generate data for fresh evaluation
    data = pipeline.generator.generate()
    X = pipeline.engineer.transform(data)
    y_true = data['is_fraud'].values
    y_scores = pipeline.score(X)
    y_pred = (y_scores >= 0.5).astype(int)

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'])
    plt.title('Confusion Matrix (Fraud Detection)')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    os.makedirs('static', exist_ok=True)
    plt.savefig('static/confusion_matrix.png')
    plt.close()

    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkorange', lw=2)
    plt.fill_between(recall, precision, step='post', alpha=0.2, color='orange')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True)
    plt.savefig('static/pr_curve.png')
    plt.close()

    print("Visualizations saved to static/ directory.")

if __name__ == "__main__":
    save_visualizations()
