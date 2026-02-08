import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os

# Disable GPU to avoid errors on systems without CUDA
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# ✅ Step 4: Load and Preprocess Data
print("Loading dataset...")
try:
    data = pd.read_csv("student_data.csv")
    print(f"Dataset loaded. Shape: {data.shape}")
except FileNotFoundError:
    print("Error: student_data.csv not found!")
    exit()

# Split input and output
# Columns: cgpa_s1, att_s1, skill_s1, ..., cgpa_s4, att_s4, skill_s4
# Target: placed
X = data.drop("placed", axis=1).values
y = data["placed"].values

# Normalize input data
# LSTM works best with data scaled between 0 and 1
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# Reshape for LSTM
# Input shape must be (samples, timesteps, features)
# We have 4 semesters (timesteps) and 3 features per semester (cgpa, att, skill)
# Total columns = 12. So 12 / 4 = 3 features.
timesteps = 4
features = 3
samples = X.shape[0]

X = X.reshape(samples, timesteps, features)
print(f"Data reshaped for LSTM: {X.shape}")

# ✅ Step 5: Build LSTM Model
print("Building LSTM model...")
model = Sequential()
# LSTM layer
model.add(LSTM(64, input_shape=(timesteps, features)))
# Output layer (Sigmoid for binary classification: 0 or 1)
model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ✅ Step 6: Train the Model
print("Training model...")
# epochs=50 is decent for this small dataset
# batch_size=1 updates weights after every sample, good for small data
history = model.fit(X, y, epochs=50, batch_size=1, verbose=1)

print("Training complete.")

# ✅ Step 7: Test with New Student Data
print("\nTesting with a new student example...")
# New student data (4 semesters)
# This student has improving stats
new_student = np.array([
    [6.2, 72, 1, 6.6, 76, 2, 7.1, 80, 3, 7.6, 85, 4]
])

# Normalize using same scaler
new_student = scaler.transform(new_student)

# Reshape
new_student = new_student.reshape(1, timesteps, features)

# Predict
prediction = model.predict(new_student)
prob = prediction[0][0]

print(f"Placement Probability: {prob:.4f}")

if prob > 0.5:
    print("✅ Student is likely to be placed")
else:
    print("❌ Student is not likely to be placed")
