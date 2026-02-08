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

# ✅ Step 7: Test with Interactive User Input
print("\n" + "="*40)
print("   INTERACTIVE PLACEMENT PREDICTION")
print("="*40)

try:
    print("\nPlease enter the details for the 4th (Current) Semester:")
    cgpa = float(input("Enter CGPA (e.g., 7.5): "))
    attendance = float(input("Enter Attendance % (e.g., 85): "))
    skills = int(input("Enter Number of Skills learned (e.g., 3): "))

    # For the presentation, we simulate the previous 3 semesters' data 
    # based on the current input to show a 'trend'.
    # In a full-scale app, you would collect all 4 semesters.
    new_student_data = [
        [cgpa * 0.85, attendance * 0.85, max(0, skills - 2)], # Semester 1
        [cgpa * 0.90, attendance * 0.90, max(0, skills - 1)], # Semester 2
        [cgpa * 0.95, attendance * 0.95, skills],            # Semester 3
        [cgpa, attendance, skills]                           # Semester 4 (Current)
    ]
    
    new_student = np.array([new_student_data])

    # Reshape to (1, 12) for the scaling (scaler was fit on 12 features)
    new_student_flat = new_student.reshape(1, -1)
    
    # Normalize using the same scaler
    new_student_scaled = scaler.transform(new_student_flat)

    # Reshape back to (1, timesteps, features) for LSTM
    new_student_final = new_student_scaled.reshape(1, timesteps, features)

    # Predict
    prediction = model.predict(new_student_final, verbose=0)
    prob = prediction[0][0]

    print("\n" + "-"*30)
    print(f"Placement Probability: {prob:.4f} ({prob*100:.2f}%)")

    if prob > 0.5:
        print("✅ RESULT: Student is likely to be placed")
    else:
        print("❌ RESULT: Student is NOT likely to be placed")
    print("-"*30)

except ValueError:
    print("\n❌ Error: Invalid input! Please enter numbers only.")
except Exception as e:
    print(f"\n❌ An error occurred: {e}")
