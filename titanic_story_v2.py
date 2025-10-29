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
# Define a custom color palette for our story
palette = {'survived': '#FFC300', 'not_survived': '#581845', 'male': '#3498DB', 'female': '#E74C3C'}
sns.set_style("darkgrid", {"axes.facecolor": "#1C2833"})

# Load the data
df = pd.read_csv('E:/Projects/Titanic survival/titanic.csv')

# --- Visual Storytelling ---

# 1. The Unseen Threads: A Correlation Heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap='viridis', fmt=".2f", annot_kws={"size": 12})
plt.title('The Unseen Threads: Correlations of Fate', fontsize=18)
plt.savefig('story_heatmap_v2.png')
plt.close()

# 2. The Great Divide: Survival by Sex and Class
plt.figure(figsize=(14, 8))
sns.swarmplot(x='Pclass', y='Age', hue='Survived', data=df, palette=['#581845', '#FFC300'], dodge=True, size=6)
plt.title('The Great Divide: Survival Across Classes', fontsize=18)
plt.savefig('story_swarm_v2.png')
plt.close()

# 3. Echoes in the Water: Age, Class, and Survival
plt.figure(figsize=(14, 8))
sns.violinplot(x="Pclass", y="Age", hue="Survived", data=df, split=True, palette=['#581845', '#FFC300'], inner="quart")
plt.title('Echoes in the Water: Age, Class, and Survival', fontsize=18)
plt.savefig('story_violin_v2.png')
plt.close()

# 4. A Woman's Chance: Survival Probability by Sex and Class
plt.figure(figsize=(12, 7))
sns.pointplot(x="Pclass", y="Survived", hue="Sex", data=df, palette=['#3498DB', '#E74C3C'])
plt.title('A Woman\'s Chance: Survival by Sex and Class', fontsize=18)
plt.savefig('story_point_class_v2.png')
plt.close()

# --- Model Interpretation with SHAP ---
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

X_train_2d, X_test_2d, _, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

X_padded = np.pad(X_scaled, ((0, 0), (0, 9 - X_scaled.shape[1])), 'constant')
X_reshaped = X_padded.reshape(-1, 3, 3, 1)
X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y, test_size=0.2, random_state=42)

# Train the model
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
shap.summary_plot(shap_values, X_test_2d, feature_names=X.columns, plot_type="bar")
plt.title('The Voice of the Data: Feature Importance', fontsize=18)
plt.savefig('story_shap_v2.png', bbox_inches='tight')
plt.close()

print("New narrative plots and SHAP summary saved.")
