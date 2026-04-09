import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("student_data.csv")

X = df[['study_hours', 'attendance', 'previous_score']]
y = df['result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

def predict_result(study, attendance, score):
    return model.predict([[study, attendance, score]])