# Sequential-model-in-Keras

This repository contains a simple example of a Sequential model built using Keras (via TensorFlow). The model demonstrates a binary classification task: predicting whether a student will pass or fail an exam based on their study hours.

## Project Overview

- **Goal:** Predict if a student will pass (1) or fail (0) based only on the number of hours they study.
- **Dataset:** Synthetic mini dataset where `hours` range from 1 to 10, and `result` is 0 (fail) for low hours, 1 (pass) for higher hours.
- **Model:** A basic neural network built with Keras' Sequential API, featuring two hidden layers.

## How it Works

1. **Data Preparation:**
   - The dataset relates hours of study to results (pass/fail).
   - Data is loaded into a pandas DataFrame.
   - Features and labels are separated (`X` and `y`).
   - Data is split into training and test sets.

2. **Preprocessing:**
   - Features are standardized using `StandardScaler` from scikit-learn to help neural network training.

3. **Model Architecture:**
   ```python
   model = Sequential()
   model.add(Dense(units=8, activation='relu', input_dim=1))   # Input + hidden
   model.add(Dense(units=4, activation='relu'))                # Second hidden
   model.add(Dense(units=1, activation='sigmoid'))             # Output layer
   ```
   - First layer: 8 neurons, ReLU activation, takes 1 input value (hours).
   - Second layer: 4 neurons, ReLU activation.
   - Output layer: 1 neuron, sigmoid activation (for binary output: pass/fail).

4. **Compilation and Training:**
   - Compiled with `adam` optimizer and `binary_crossentropy` loss.
   - Trained for 50 epochs.

5. **Evaluation & Prediction:**
   - The model is evaluated for accuracy.
   - Example code shows prediction for a student who studies 5 hours.
   - Loss plot visualizes training.

## Code Used

- **Python packages:** `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `tensorflow.keras`
- **Notebook:** See [`Sequential_model_in_Keras(Project_Student_Pass_Fail_Prediction_(Binary_Classification)).ipynb`](Sequential_model_in_Keras(Project_Student_Pass_Fail_Prediction_(Binary_Classification)).ipynb) for the full code.

### Sample: Data Creation & Model Building

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Example data: study hours vs result
data = {
    'hours': [1,2,3,4,5,6,7,8,9,10],
    'result': [0,0,0,0,1,1,1,1,1,1]
}
df = pd.DataFrame(data)
X = df[['hours']]
y = df['result']

# Split and scale data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build model
model = Sequential()
model.add(Dense(8, activation='relu', input_dim=1))
model.add(Dense(4, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, verbose=1)
```

## Results

- The model achieves high accuracy on this small example dataset.
- Example use: Given hours studied, the model returns whether a student is likely to pass or fail.
- Visualization of the model's loss curve is included for training diagnostics.

---

Feel free to open the notebook and try your own experiments!
