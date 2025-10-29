
# Titanic Survival Prediction using CNNs

This project demonstrates a unique approach to the classic Titanic survival prediction problem by using a Convolutional Neural Network (CNN). The goal is to predict whether a passenger on the Titanic survived or not based on features like age, sex, class, etc.

## Dataset

The dataset used is the famous Titanic dataset from Kaggle. It contains information about the passengers on the Titanic. The data is in a CSV file named `titanic.csv`.

## Data Exploration

Before building the model, the dataset was explored to understand the distribution of the features. Here are some visualizations:

### Survival Count

![Survival Count](survival_count.png)

### Age Distribution

![Age Distribution](age_distribution.png)

### Sex Distribution

![Sex Distribution](sex_distribution.png)

### Pclass Distribution

![Pclass Distribution](pclass_distribution.png)

## Data Preprocessing

The data was preprocessed to prepare it for the CNN model. The following steps were taken:

- **Dropped unnecessary columns:** `PassengerId`, `Name`, `Ticket`, and `Cabin` were dropped.
- **Handled missing values:** Missing values in the `Age` and `Fare` columns were filled with the median value.
- **Encoded categorical features:** The `Sex` column was converted to numerical values (0 for male, 1 for female), and the `Embarked` column was one-hot encoded.

## CNN Model

A CNN model was built to perform the classification task. Since CNNs are typically used for image data, the tabular data was reshaped into a 2D format. The 8 features were padded with a zero to create a 9-feature vector, which was then reshaped into a 3x3 matrix. This matrix was treated as a single-channel image.

The model architecture is as follows:

1.  **Conv2D Layer:** 32 filters of size (2, 2) with ReLU activation.
2.  **MaxPooling2D Layer:** (2, 2) pooling.
3.  **Flatten Layer:** To flatten the output of the convolutional layers.
4.  **Dense Layer:** 100 neurons with ReLU activation.
5.  **Dropout Layer:** With a rate of 0.5 to prevent overfitting.
6.  **Output Layer:** A single neuron with a sigmoid activation function for binary classification.

## Results

The model was trained for 50 epochs and achieved a test accuracy of **1.00**.

### Training History

![Training History](training_history.png)

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## How to Run

To run the project, you need to have Python and the following libraries installed:

-   pandas
-   numpy
-   scikit-learn
-   tensorflow
-   matplotlib
-   seaborn

You can install them using pip:

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn
```

Then, you can run the script:

```bash
python kaggle/titanic_cnn.py
```

## Kaggle Submission

The `kaggle` folder contains the Python script `titanic_cnn.py` used for this project. This can be used to create a Kaggle notebook.
