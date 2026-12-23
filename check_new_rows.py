"""How much of the test score is memory?

Many websites in this data share the same 30 answers, so a test row can also occur in the
training rows. This script trains the network of the notebook three times and scores the rows
it has already seen apart from the rows that are new. It takes about half a minute on a laptop CPU.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras.layers import Dense, Dropout

data = pd.read_csv(Path(__file__).parent / 'data' / 'Phising_Training_Dataset.csv')
x, y = data.drop(columns=['key', 'Result']), data['Result'].replace(-1, 0)

# Same split and scaling as the notebook
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(x_train)
known = set(map(tuple, x_train.to_numpy()))
seen = np.array([tuple(row) in known for row in x_test.to_numpy()])

scores = []
for seed in (0, 1, 2):
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input((x.shape[1],)),
        Dense(64, activation='relu'), Dropout(0.3),
        Dense(32, activation='relu'), Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid'),
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(scaler.transform(x_train), y_train, epochs=20, batch_size=32, validation_split=0.2,
              callbacks=[stop], verbose=0)
    right = (model.predict(scaler.transform(x_test), verbose=0).ravel() > 0.5) == (y_test.to_numpy() == 1)
    scores.append((right.mean(), right[seen].mean(), right[~seen].mean()))
    print(f'seed {seed}: all {scores[-1][0]:.4f}, already seen {scores[-1][1]:.4f}, new {scores[-1][2]:.4f}')

everything, old, new = np.mean(scores, axis=0)
print(f'\nAccuracy on all {len(y_test):,} test rows: {everything:.4f}')
print(f'  {seen.sum():,} rows that also occur in the training data: {old:.4f}')
print(f'  {(~seen).sum():,} rows that are new: {new:.4f}')
