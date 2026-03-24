import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

# Import our new SOTA Bit-Plane Extractor
from ai_model.hpf_filter import apply_hpf

IMG_SIZE = 128  
EPOCHS = 15     
BATCH_SIZE = 16 

def process_image(img_path):
    filtered = apply_hpf(img_path)
    h, w = filtered.shape
    # Crop the top-left corner where the stego-data starts
    if h >= IMG_SIZE and w >= IMG_SIZE:
        processed = filtered[0:IMG_SIZE, 0:IMG_SIZE]
    else:
        processed = cv2.resize(filtered, (IMG_SIZE, IMG_SIZE)) 
    return processed

def load_and_filter_data():
    clean_dir = "data/cover_images"
    stego_dir = "data/stego_images"
    
    X, y = [], []
    
    print("🔍 Loading Clean Images (Label 0)...")
    for img_name in os.listdir(clean_dir):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')): continue
        try:
            processed = process_image(os.path.join(clean_dir, img_name))
            X.append(processed)
            y.append(0)
        except Exception: pass
            
    print("🦠 Loading Infected Images (Label 1)...")
    for img_name in os.listdir(stego_dir):
        if not img_name.lower().endswith('.png'): continue 
        try:
            processed = process_image(os.path.join(stego_dir, img_name))
            X.append(processed)
            y.append(1)
        except Exception: pass
            
    print("\n⚙️ Normalizing matrix data...")
    X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y = np.array(y)
    
    return X, y

def build_model():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(), # Locks onto the bit-plane differences
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(), 
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(), 
        
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5), 
        layers.Dense(1, activation='sigmoid') 
    ])
    
    optimizer = Adam(learning_rate=0.0001)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    print("--- 🛡️ INITIATING ZEN-HACK AI TRAINING SEQUENCE ---")
    
    X, y = load_and_filter_data()
    if len(X) == 0:
        print("\n[!] ERROR: No data found.")
        exit()
        
    print(f"\nTotal dataset size: {len(X)} images ready for training.")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n🧠 Constructing Convolutional Neural Network...")
    model = build_model()
    
    print("\n⚡ Beginning Deep Learning Training...")
    history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test))
    
    os.makedirs("ai_model/saved_models", exist_ok=True)
    save_path = "ai_model/saved_models/stego_auditor_weights.keras"
    model.save(save_path)
    
    print(f"\n✅ SUCCESS! AI Brain compiled and saved to {save_path}")