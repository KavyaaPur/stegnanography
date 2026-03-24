import os
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from ai_model.mini_srm import extract_srm_features

def load_data():
    clean_dir = "data/cover_images"
    stego_dir = "data/stego_images"
    
    clean_files = [f for f in os.listdir(clean_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.pgm'))]
    stego_files = [f for f in os.listdir(stego_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.pgm'))]
    
    # ⚖️ Force a perfect 50/50 fight. No more lazy AI.
    min_count = min(len(clean_files), len(stego_files))
    clean_files = clean_files[:min_count]
    stego_files = stego_files[:min_count]
    
    X, y = [], []
    
    print(f"🔍 Sweeping ENTIRE canvas of {min_count} Clean Images (Label 0)...")
    for img_name in clean_files:
        features = extract_srm_features(os.path.join(clean_dir, img_name))
        if features is not None:
            X.append(features)
            y.append(0)
            
    print(f"🦠 Sweeping ENTIRE canvas of {min_count} Infected Images (Label 1)...")
    for img_name in stego_files:
        features = extract_srm_features(os.path.join(stego_dir, img_name))
        if features is not None:
            X.append(features)
            y.append(1)
            
    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("--- 🛡️ INITIATING ZEN-HACK FULL-CANVAS SVM TRAINING ---")
    
    X, y = load_data()
    
    if len(X) == 0:
        print("\n[!] CRITICAL ERROR: No data found.")
        exit()
        
    print(f"\n📊 DATASET AUDIT:")
    print(f"   Clean Images:    {np.sum(y == 0)}")
    print(f"   Infected Images: {np.sum(y == 1)}")
        
    print(f"\nExtracted {X.shape[1]}-point Security Fingerprints. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("⚙️ Constructing Scaled Support Vector Machine (SVM) Pipeline...")
    svm_pipeline = make_pipeline(
        StandardScaler(), 
        SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', probability=True)
    )
    
    print("⚡ Training SOTA Support Vector Model...")
    svm_pipeline.fit(X_train, y_train)
    
    print("📊 Evaluating Model against unseen data...")
    y_pred = svm_pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n🎯 FINAL VALIDATION ACCURACY: {acc * 100:.2f}%")
    print("\nDetailed Security Report:")
    print(classification_report(y_test, y_pred, target_names=["Clean", "Infected"]))
    
    os.makedirs("ai_model/saved_models", exist_ok=True)
    save_path = "ai_model/saved_models/stego_rf_model.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(svm_pipeline, f)
        
    print(f"\n✅ SUCCESS! Ultimate SVM Brain compiled and saved to {save_path}")