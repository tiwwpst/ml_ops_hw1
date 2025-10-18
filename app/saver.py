import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

def save_predictions(predictions, output_path):
    submission = pd.DataFrame({'prediction': predictions})
    submission.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

def save_feature_importance(feature_importance, output_path):
    with open(output_path, 'w') as f:
        json.dump(feature_importance, f, indent=2)
    print(f"Feature importance saved to {output_path}")

def plot_prediction_density(probabilities, output_path):
    plt.figure(figsize=(10, 6))
    sns.kdeplot(probabilities, fill=True)
    plt.title('Density Plot of Model Prediction Probabilities')
    plt.xlabel('Prediction Probability')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Density plot saved to {output_path}")