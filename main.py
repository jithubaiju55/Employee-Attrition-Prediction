import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('HR-Employee-Attrition.csv')

print("Original Dataset Shape:", df.shape)
print("\nAttrition Distribution:")
print(df['Attrition'].value_counts())
print(f"\nAttrition Percentage:")
print(df['Attrition'].value_counts(normalize=True) * 100)

# Data Preprocessing
# Drop irrelevant columns
columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns_to_drop, axis=1)

# Encode target variable
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

# Separate features and target
features_to_keep = [
    'Age','Gender','Department','JobRole','MonthlyIncome','OverTime',
    'JobSatisfaction','EnvironmentSatisfaction','WorkLifeBalance',
    'YearsAtCompany','DistanceFromHome','MaritalStatus',
    'JobLevel','TotalWorkingYears'
]
df = df[features_to_keep + ['Attrition']]

X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Encode categorical variables
label_encoders = {}
categorical_columns = X.select_dtypes(include=['object']).columns

for col in categorical_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "="*50)
print("Before SMOTE:")
print(f"Training set shape: {X_train.shape}")
print(f"Training set Attrition distribution:\n{y_train.value_counts()}")

# Apply SMOTE to balance the dataset
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print("\n" + "="*50)
print("After SMOTE:")
print(f"Balanced training set shape: {X_train_balanced.shape}")
print(f"Balanced training set Attrition distribution:\n{y_train_balanced.value_counts()}")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest Model
print("\n" + "="*50)
print("Training Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

model.fit(X_train_scaled, y_train_balanced)

# Make predictions
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)

# Evaluate the model
print("\n" + "="*50)
print("Model Evaluation:")
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Attrition', 'Attrition']))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature Importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "="*50)
print("Top 10 Most Important Features:")
print(feature_importance.head(10))

# Save the model and preprocessing objects
print("\n" + "="*50)
print("Saving model and preprocessing objects...")

joblib.dump(model, 'attrition_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')
joblib.dump(X.columns.tolist(), 'feature_names.pkl')

print("Model saved as 'attrition_model.pkl'")
print("Scaler saved as 'scaler.pkl'")
print("Label encoders saved as 'label_encoders.pkl'")
print("Feature names saved as 'feature_names.pkl'")

print("\n" + "="*50)
print("Training Complete! ✓")
print("="*50)