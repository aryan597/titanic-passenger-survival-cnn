
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# --- Narrative Setup ---
# Define a custom color palette
palette = {'survived': '#FFD700', 'not_survived': '#808080', 'male': '#ADD8E6', 'female': '#FFB6C1'}
sns.set_style("whitegrid", {"axes.facecolor": "#F0F8FF"})

# Load the data
df = pd.read_csv('E:/Projects/Titanic survival/titanic.csv')

# --- Visualizations for Storytelling ---

# 1. Correlation Heatmap
plt.figure(figsize=(10, 8))
# Select only numeric columns for correlation
numeric_cols = df.select_dtypes(include=np.number).columns
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Between Features', fontsize=16)
plt.savefig('narrative_heatmap.png')
plt.close()

# 2. Age, Sex, and Survival Swarm Plot
plt.figure(figsize=(12, 8))
sns.swarmplot(x='Survived', y='Age', hue='Sex', data=df, palette=['#ADD8E6', '#FFB6C1'], dodge=True)
plt.title('Survival by Age and Sex', fontsize=16)
plt.xticks([0, 1], ['Did not Survive', 'Survived'])
plt.savefig('narrative_swarm.png')
plt.close()

# 3. Pclass and Age Violin Plot
plt.figure(figsize=(12, 8))
sns.violinplot(x='Pclass', y='Age', hue='Survived', data=df, split=True, palette=['#808080', '#FFD700'], inner="quart")
plt.title('Distribution of Age Across Classes', fontsize=16)
plt.savefig('narrative_violin.png')
plt.close()

# 4. Survival Probability by Pclass and Sex
plt.figure(figsize=(10, 6))
sns.pointplot(x='Pclass', y='Survived', hue='Sex', data=df, palette=['#ADD8E6', '#FFB6C1'])
plt.title('Survival Probability by Class and Sex', fontsize=16)
plt.savefig('narrative_point_class.png')
plt.close()

# 5. Survival Probability by Embarkation and Sex
plt.figure(figsize=(10, 6))
sns.pointplot(x='Embarked', y='Survived', hue='Sex', data=df, palette=['#ADD8E6', '#FFB6C1'])
plt.title('Survival Probability by Port of Embarkation and Sex', fontsize=16)
plt.savefig('narrative_point_embarked.png')
plt.close()


# --- Model and SHAP Interpretation ---
# Preprocessing for the model
df_processed = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)
df_processed['Age'] = df_processed['Age'].fillna(df_processed['Age'].median())
df_processed['Fare'] = df_processed['Fare'].fillna(df_processed['Fare'].median())
df_processed['Sex'] = df_processed['Sex'].map({'male': 0, 'female': 1})
df_processed = pd.get_dummies(df_processed, columns=['Embarked'], drop_first=True)

X = df_processed.drop('Survived', axis=1)
y = df_processed['Survived']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split scaled 2D data for SHAP
X_train_2d, X_test_2d, _, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Pad and reshape for CNN
X_padded = np.pad(X_scaled, ((0, 0), (0, 9 - X_scaled.shape[1])), 'constant')
X_reshaped = X_padded.reshape(-1, 3, 3, 1)
X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y, test_size=0.2, random_state=42)

# Train the model (same as before)
model = Sequential([
    Conv2D(32, (2, 2), activation='relu', input_shape=(3, 3, 1)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(100, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test), verbose=0)

# SHAP Explainer
def predict_fn(x):
    x_padded = np.pad(x, ((0, 0), (0, 9 - x.shape[1])), 'constant')
    x_reshaped = x_padded.reshape(-1, 3, 3, 1)
    return model.predict(x_reshaped)

explainer = shap.KernelExplainer(predict_fn, X_train_2d)
shap_values = explainer.shap_values(X_test_2d)

# SHAP Summary Plot
plt.figure()
shap.summary_plot(shap_values, X_test_2d, feature_names=X.columns)
plt.savefig('narrative_shap.png', bbox_inches='tight')
plt.close()

print("Narrative plots and SHAP summary saved.")
