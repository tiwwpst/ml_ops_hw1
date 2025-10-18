import os
import sys
import pandas as pd
from preprocess import preprocess_data
from inference import load_model, predict, get_feature_importance
from saver import save_predictions, save_feature_importance, plot_prediction_density

def main():
    input_file = '/input/test.csv'
    output_dir = '/output'
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        print("Loading input data...")
        test_data = pd.read_csv(input_file)
        print(f"Loaded data with shape: {test_data.shape}")
        
        print("Preprocessing data...")
        processed_data = preprocess_data(test_data)
        print(f"Processed data shape: {processed_data.shape}")
        
        print("Loading model...")
        model = load_model()
        
        print("Making predictions...")
        predictions, probabilities = predict(model, processed_data)
        print(f"Made {len(predictions)} predictions")
        
        print("Saving results...")
        save_predictions(predictions, os.path.join(output_dir, 'submission.csv'))
        
        feature_names = list(processed_data.columns)
        top_features = get_feature_importance(model, feature_names, top_n=5)
        save_feature_importance(top_features, os.path.join(output_dir, 'feature_importance.json'))
        
        plot_prediction_density(probabilities, os.path.join(output_dir, 'prediction_density.png'))
        
        print("All operations completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()