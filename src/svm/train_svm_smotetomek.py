import sys
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score
from imblearn.combine import SMOTETomek 

# --- UTILS IMPORT SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__)) # src/svm
parent_dir = os.path.dirname(current_dir)                # src
grandparent_dir = os.path.dirname(parent_dir)            # Project Root Directory

sys.path.append(parent_dir) 
from utils import load_and_preprocess_data

def main():
    # 1. LOAD DATA
    print("Loading data...")
    # Data path adjusted relative to the project root
    data_path = os.path.join(grandparent_dir, 'data', 'bank-additional-full.csv')
    X_train, X_test, Y_train, Y_test = load_and_preprocess_data(data_path)

    # 2. APPLY SMOTETomek
    smt = SMOTETomek(random_state=42)
    X_res, Y_res = smt.fit_resample(X_train, Y_train)
    
    # 3. SVM CONFIGURATIONS
    svm_configs = [
        {
            'name': 'Linear_SVM',
            'pipeline': make_pipeline(StandardScaler(), SVC(kernel='linear', random_state=42)),
            'params': {'svc__C': [0.1, 1, 10]}
        },
        {
            'name': 'RBF_SVM',
            'pipeline': make_pipeline(StandardScaler(), SVC(kernel='rbf', random_state=42)),
            'params': {'svc__C': [1, 10], 'svc__gamma': ['scale', 0.1]}
        },
        {
            'name': 'Polynomial_SVM',
            'pipeline': make_pipeline(StandardScaler(), SVC(kernel='poly', random_state=42)),
            'params': {'svc__degree': [2, 3], 'svc__C': [1, 10]}
        }
    ]

    best_global_f1 = 0
    best_global_model = None
    best_global_name = ""

    # 4. TRAINING LOOP
    for config in svm_configs:
        print(f"\n--- Training Model: {config['name']} (SMOTETomek) ---")
        
        grid = GridSearchCV(
            config['pipeline'], 
            config['params'], 
            cv=3, 
            scoring='f1', # We optimize for F1 Score due to imbalance
            n_jobs=-1,
            verbose=2
        )
        
        # Fit on RESAMPLED data
        grid.fit(X_res, Y_res)
        
        # Predict on ORIGINAL TEST set
        best_model = grid.best_estimator_
        predictions = best_model.predict(X_test)
        f1 = f1_score(Y_test, predictions)
        
        print(f"Best Params: {grid.best_params_}")
        print(f"Test F1 Score: {f1:.4f}")

        if f1 > best_global_f1:
            best_global_f1 = f1
            best_global_model = best_model
            best_global_name = config['name']

    # 5. SAVE THE BEST MODEL
    print("="*50)
    print(f"WINNING MODEL for SMOTETomek Method: {best_global_name} (F1: {best_global_f1:.4f})")
    
    models_dir = os.path.join(grandparent_dir, 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    save_path = os.path.join(models_dir, 'best_svm_smotetomek.joblib')
    joblib.dump(best_global_model, save_path)
    print(f"Model saved: {save_path}")

if __name__ == "__main__":
    main()