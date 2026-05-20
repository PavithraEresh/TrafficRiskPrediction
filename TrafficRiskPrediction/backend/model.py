import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier

def generate_synthetic_data(n_samples=2000):
    # Features: [vehicle_count, avg_speed]
    X = []
    y = []
    
    for _ in range(n_samples):
        # random count between 0 and 50
        count = np.random.randint(0, 50)
        # random speed between 0 and 120 km/h
        speed = np.random.randint(0, 120)
        
        # Determine logical traffic risk
        # LOW if count < 15 and speed is moderate (30-70)
        # MEDIUM if count is high (>15) but speed is low (<30) -> Traffic jam
        # HIGH if count > 20 and speed > 70 (Fast moving dense traffic) or speed > 100
        
        if speed > 90 or (count > 20 and speed > 70):
            label = "HIGH"
        elif count > 25 and speed < 30:
            label = "MEDIUM"
        elif count < 15 and 30 <= speed <= 70:
            label = "LOW"
        else:
            # Randomize the rest between Low and Medium somewhat logically
            if speed > 70:
                label = "MEDIUM"
            else:
                label = "LOW"
                
        X.append([count, speed])
        y.append(label)
        
    return np.array(X), np.array(y)

def train_and_save_model(model_path="risk_model.pkl"):
    print("Generating synthetic traffic data...")
    X, y = generate_synthetic_data()
    
    print("Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {model_path}")
    
if __name__ == "__main__":
    train_and_save_model()
