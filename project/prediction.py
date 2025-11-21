import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

# Step 1: Load the data
print("Loading data...")
df = pd.read_csv('Rainfall.csv')

# Step 2: Data Cleaning
print("Cleaning data...")
# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Handle missing values
df = df.dropna()

# Step 3: Feature Engineering
print("Preparing features...")
# Convert rainfall to binary (yes=1, no=0)
df['rainfall_binary'] = df['rainfall'].apply(lambda x: 1 if x == 'yes' else 0)

# Select features for prediction
feature_columns = ['pressure', 'maxtemp', 'temparature', 'mintemp', 
                   'dewpoint', 'humidity', 'cloud', 'sunshine', 
                   'winddirection', 'windspeed']

X = df[feature_columns]
y = df['rainfall_binary']

# Step 4: Split data into training and testing sets
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Feature Scaling
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 6: Train the Model
print("Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# Step 7: Evaluate the Model
print("\nEvaluating model...")
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, 
                          target_names=['No Rain', 'Rain']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 8: Feature Importance
print("\nFeature Importance:")
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(feature_importance)

# Step 9: Save the model and scaler
print("\nSaving model and scaler...")
with open('rainfall_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\n✅ Model training complete!")
print("Files saved: rainfall_model.pkl, scaler.pkl")
