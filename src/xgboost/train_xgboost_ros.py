import sys
import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier,RandomForestClassifier
from sklearn.tree import DecisionTreeClassifierfrom 
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from xgboost import XGBClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE

# --- UTILS IMPORT SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__)) 
parent_dir = os.path.dirname(current_dir)                
grandparent_dir = os.path.dirname(parent_dir)

sys.path.append(parent_dir) 
from utils import load_and_preprocess_data

def main():
    # 1. LOAD DATA
    print("Loading data...")
    data_path = os.path.join(grandparent_dir, 'data', 'bank-additional-full.csv')
    
    X_train, X_test, Y_train, Y_test = load_and_preprocess_data(data_path)
    
    # Handling Unbalance Data Part of Preprocessing
    ros = RandomOverSampler(random_state=42)
    X_train, Y_train = ros.fit_resample(X_train, Y_train)

    #Creating Pipeline
    # I removed the FunctionTransformer(apply_preprocessing) part from here because it was preprocessing twice
    pipelinexgb = make_pipeline(
        StandardScaler(),
        XGBClassifier()
    )
    xgb_param_grid = {
        'xgbclassifier__learning_rate': [0.01, 0.1, 0.2],
        'xgbclassifier__n_estimators': [50, 100, 200],
        'xgbclassifier__max_depth': [3, 5, 7],
        'xgbclassifier__objective': ['binary:logistic']
    }

    # Create and fit the grid search
    grid = GridSearchCV(pipelinexgb, xgb_param_grid, cv=2)
    grid.fit(X_train, Y_train)

    # Get the best pipeline (including the best model with hyperparameters)
    best_pipeline = grid.best_estimator_
    
    # Make predictions on the test set using the best pipeline
    predictions = best_pipeline.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(Y_test, predictions)
    print(f'Accuracy: {accuracy}')

    recall = recall_score(Y_test, predictions)
    print(f"Recall: {recall}")

    precision = precision_score(Y_test, predictions)
    print(f"Precision: {precision}")

    f1 = f1_score(Y_test, predictions)
    print(f"F1 Score: {f1}")

    print("Best parameters:", grid.best_params_)
    
    # 5. SAVE THE BEST MODEL
    print("="*50)
    
    models_dir = os.path.join(grandparent_dir, 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    save_path = os.path.join(models_dir, 'best_xgboost_ros.joblib')
    joblib.dump(best_pipeline, save_path)
    print(f"Model saved: {save_path}")

if __name__ == "__main__":
    main()