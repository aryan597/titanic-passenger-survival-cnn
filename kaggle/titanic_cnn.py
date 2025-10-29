import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
df = pd.read_csv('E:/Projects/Titanic survival/titanic.csv')

# --- Data Exploration Visualizations ---
numeric_df = df.select_dtypes(include=np.number)

# Survived Count
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.savefig('survival_count.png')
plt.close()

# Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Age'].dropna(), kde=True)
plt.title('Age Distribution')
plt.savefig('age_distribution.png')
plt.close()

# Sex Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', data=df)
plt.title('Sex Distribution')
plt.savefig('sex_distribution.png')
plt.close()

# Pclass Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', data=df)
plt.title('Pclass Distribution')
plt.savefig('pclass_distribution.png')
plt.close()

# --- Preprocessing ---
# Drop unnecessary columns
df_processed = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

# Fill missing values
df_processed['Age'] = df_processed['Age'].fillna(df_processed['Age'].median())
df_processed['Fare'] = df_processed['Fare'].fillna(df_processed['Fare'].median())

# Encode categorical features
df_processed['Sex'] = df_processed['Sex'].map({'male': 0, 'female': 1})
df_processed = pd.get_dummies(df_processed, columns=['Embarked'], drop_first=True)

# --- CNN Model Training ---
# Separate features and target
X = df_processed.drop('Survived', axis=1)
y = df_processed['Survived']

# Scale numerical features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Pad features to a 3x3 shape
X_padded = np.pad(X_scaled, ((0, 0), (0, 9 - X_scaled.shape[1])), 'constant')

# Reshape for CNN
X_reshaped = X_padded.reshape(-1, 3, 3, 1)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y, test_size=0.2, random_state=42)

# Build the CNN model
model = Sequential([
    Conv2D(32, (2, 2), activation='relu', input_shape=(3, 3, 1)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(100, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test), verbose=0)

# --- Evaluation and Visualization ---
# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f'Test Accuracy: {accuracy:.2f}')

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png')
plt.close()

# Confusion Matrix
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.close()

print("Plots saved as PNG files.")

# --- Create Submission File ---
# We need to get the passenger ids for the test set.
# We can get it by splitting the original dataframe with the same random state.
X_orig = df.drop("Survived", axis=1)
y_orig = df["Survived"]
_, X_test_orig, _, _ = train_test_split(X_orig, y_orig, test_size=0.2, random_state=42)


# Create submission dataframe
submission = pd.DataFrame({
    "PassengerId": X_test_orig['PassengerId'],
    "Survived": y_pred.flatten()
})

# Save submission file
submission.to_csv('kaggle/submission.csv', index=False)

print("Submission file created as kaggle/submission.csv")