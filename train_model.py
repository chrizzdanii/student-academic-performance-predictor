
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


MODEL_FILE = "model.joblib"
ENC_FILE = "encoder.joblib"
SYNTHETIC_DATA_CSV = "synthetic_train.csv"


FEATURE_COLS = ['study_hours', 'attendance', 'sleep_hours', 'past_grade',
                'assignments_avg', 'participation', 'internet_access']

def create_synthetic_data(n=5000):
    
    np.random.seed(42)
    
    study_hours = np.clip(np.random.normal(10, 5, n), 0, 40)
    attendance = np.clip(np.random.normal(80, 15, n), 30, 100)
    past_grade = np.clip(np.random.normal(60, 20, n), 0, 100)
    participation = np.clip(np.random.normal(5, 3, n), 0, 10)
    assignments_avg = np.clip(np.random.normal(65, 18, n), 0, 100)
    internet_access = np.random.choice([0, 1], size=n, p=[0.2, 0.8])
    sleep_hours = np.round(np.clip(np.random.normal(7, 1.2, n), 3, 10), 1)

    final_score = (
        0.35 * study_hours +
        0.3 * attendance +
        0.2 * past_grade +
        0.2 * assignments_avg +
        4 * participation +
        np.where(internet_access == 1, 5, -3) +
        np.random.normal(0, 3, n)
    )

    final_score = np.clip(final_score, 0, 100)
    performance_label = pd.cut(final_score, bins=[-1, 49.999, 74.999, 100],
                               labels=['Fail', 'Pass', 'Distinction'])

    df = pd.DataFrame({
        'study_hours': np.round(study_hours, 1),
        'attendance': np.round(attendance, 1),
        'sleep_hours': sleep_hours,
        'past_grade': np.round(past_grade, 1),
        'assignments_avg': np.round(assignments_avg, 1),
        'participation': participation,
        'internet_access': internet_access,
        'final_grade': np.round(final_score, 1),
        'performance': performance_label.astype(str)
    })

   
    extra_rows = pd.DataFrame([
        {'study_hours':5,'attendance':45,'sleep_hours':5,'past_grade':30,
         'assignments_avg':40,'participation':2,'internet_access':0,
         'final_grade':45,'performance':'Fail'},
        {'study_hours':12,'attendance':72,'sleep_hours':6,'past_grade':60,
         'assignments_avg':70,'participation':6,'internet_access':1,
         'final_grade':70,'performance':'Pass'},
        {'study_hours':28,'attendance':96,'sleep_hours':7,'past_grade':92,
         'assignments_avg':95,'participation':9,'internet_access':1,
         'final_grade':95,'performance':'Distinction'}
    ])
    
    df = pd.concat([df, extra_rows], ignore_index=True)
    
   
    min_count = df['performance'].value_counts().min()
    df_balanced = df.groupby('performance').apply(lambda x: x.sample(min_count, random_state=42)).reset_index(drop=True)
    
    
    df_balanced.to_csv(SYNTHETIC_DATA_CSV, index=False)
    
    return df_balanced

def train_model():
    df = create_synthetic_data()
    
    X = df[FEATURE_COLS]
    y = df['performance'].astype(str)
    
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    
    clf = RandomForestClassifier(
        n_estimators=250,
        class_weight='balanced',
        random_state=42
    )
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[INFO] RandomForest trained. Test accuracy: {acc:.3f}")
    
    
    joblib.dump(clf, MODEL_FILE)
    joblib.dump(le, ENC_FILE)
    print(f"[INFO] Model saved to {MODEL_FILE}, encoder saved to {ENC_FILE}")

if __name__ == "__main__":
    train_model()
