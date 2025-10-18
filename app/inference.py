import pandas as pd
from catboost import CatBoostClassifier, Pool
import os

def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'model.cbm')
    model = CatBoostClassifier()
    model.load_model(model_path)
    return model

def predict(model, data):
    features = [c for c in data.columns]
    cat_features = [i for i, c in enumerate(features) if data[c].dtype == "object"]
    test_pool = Pool(data, cat_features=cat_features)
    predictions = model.predict(test_pool).astype(int).ravel()
    probabilities = model.predict_proba(test_pool)[:, 1]
    return predictions, probabilities

def get_feature_importance(model, feature_names, top_n=5):
    importance = model.get_feature_importance()
    feature_imp_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False).head(top_n)
    return dict(zip(feature_imp_df['feature'], feature_imp_df['importance']))