import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = 'data/wine_quality'
RED_WINE = 'winequality-red.csv'
WHITE_WINE = 'winequality-white.csv'

df1 = pd.read_csv(os.path.join(BASE_DIR, RED_WINE), delimiter=';')
df2 = pd.read_csv(os.path.join(BASE_DIR, WHITE_WINE), delimiter=';')
df = pd.concat((df1, df2), axis=0)
X, y = df.loc[:, df.columns != 'quality'], df['quality']

# Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=21)

# Normalization -> Standardization
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train_norm = (X_train - mean) / std
X_test_norm = (X_test - mean) / std

X_train_norm = X_train_norm.to_numpy()
X_test_norm = X_test_norm.to_numpy()
y_train = y_train.to_numpy()
y_test = y_test.to_numpy()

# Decision Tree Implementation
dt = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=5
)
dt.fit(X_train_norm, y_train)

preds = dt.predict(X_test_norm)
F1 = f1_score(y_test, preds, average='micro')
print('---Decision Tree Classifier---')
print(f'F1 Score: {F1}')

# Random Forest Implementation
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=5
)
rf.fit(X_train_norm, y_train)

preds = rf.predict(X_test_norm)
F1 = f1_score(y_test, preds, average='micro')
print('---Random Forest Classifier---')
print(f'F1 Score: {F1}')