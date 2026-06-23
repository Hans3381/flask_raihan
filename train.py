import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

def train():
    print("Downloading dataset...")
    url = "https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv"
    try:
        df = pd.read_csv(url)
    except Exception as e:
        print(f"Failed to download dataset from github: {e}")
        # Try fallback URL or create mock/local file if needed
        # Let's use the github raw link which is highly reliable.
        raise e

    print("Dataset columns before rename:", df.columns.tolist())
    
    # Rename columns to match app.py expectations
    df = df.rename(columns={
        'BloodPressure': 'Blood Pressure',
        'DiabetesPedigreeFunction': 'Diabetes PedigreeFunction'
    })
    
    feature_cols = [
        'Pregnancies', 'Glucose', 'Blood Pressure', 'SkinThickness', 
        'Insulin', 'BMI', 'Diabetes PedigreeFunction', 'Age'
    ]
    
    X = df[feature_cols]
    y = df['Outcome']
    
    print("Fitting scaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Training Decision Tree model...")
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_scaled, y)
    
    print("Training SVC model...")
    svc = SVC(random_state=42)
    svc.fit(X_scaled, y)
    
    # Save the models as a list [Decision Tree, SVC]
    print("Saving model.pkl...")
    with open('model.pkl', 'wb') as file:
        pickle.dump([dt, svc], file)
        
    print("Saving scaler.pkl...")
    with open('scaler.pkl', 'wb') as file:
        pickle.dump(scaler, file)
        
    print("Training complete successfully!")

if __name__ == '__main__':
    train()
