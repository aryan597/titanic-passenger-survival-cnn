
# The Story of the Titanic: A Visual Narrative of Survival

Behind every row in this dataset was a soul on a fateful night in 1912. This is not just an analysis of data, but a story of the people aboard the Titanic, told through the lens of a Convolutional Neural Network. We will explore the factors that played a role in their survival, not as mere statistics, but as echoes of the choices made and the circumstances faced in one of history's most infamous maritime disasters.

## The Voyage Begins: Exploring the Data

Before we ask our model to learn from the data, we must first listen to the stories it has to tell. We begin by exploring the relationships between the different aspects of the passengers' lives on board.

### The Web of Fate: A Correlation Heatmap

This heatmap reveals the subtle and overt connections between the different features in our dataset. The colors whisper tales of class, fare, and survival, guiding our journey into the heart of the data.

![Correlation Heatmap](narrative_heatmap.png)
*A look at the correlations between the features of the dataset. We can see a strong negative correlation between Pclass and Fare, which is expected, as higher class tickets cost more.*

### A Tale of Two Genders: Survival by Age and Sex

Here, we see the faces of the passengers, represented as dots, scattered across the dimensions of age and survival. The colors tell a story of "women and children first," a mantra that echoed through the chaos of that night.

![Survival by Age and Sex](narrative_swarm.png)
*Each dot is a person. We can clearly see that females had a much higher survival rate than males. The story of "women and children first" is vividly painted in this chart.*

### The Decks of Destiny: Class and Survival

The violin plot below sings a somber song of class and fate. The width of the violins shows the density of passengers at different ages for each class, while the colors reveal the stark reality of survival. For some, the deck they slept on was a deciding factor in their destiny.

![Distribution of Age Across Classes](narrative_violin.png)
*The distribution of age across the different classes, split by survival. We can see that in the first class, a larger proportion of passengers survived compared to the third class.*

### The Price of a Life: Survival by Class and Sex

This plot shows the probability of survival based on the class and sex of a passenger. It's a stark reminder that on the Titanic, not all lives were valued equally.

![Survival Probability by Class and Sex](narrative_point_class.png)
*The probability of survival for each class, separated by sex. The advantage of being a female in the first class is tragically clear.*

### The Last Port of Call: Survival by Embarkation

Even the port where a passenger boarded the Titanic seems to have played a role in their fate. This plot shows the survival probability based on the port of embarkation.

![Survival Probability by Port of Embarkation and Sex](narrative_point_embarked.png)
*Survival probability based on the port of embarkation. Passengers who boarded at Cherbourg (C) had a higher survival rate.*

## The Mind of the Machine: Interpreting the CNN

We have built a Convolutional Neural Network to learn the patterns of survival from the data. But what has it learned? We turn to SHAP (SHapley Additive exPlanations) to understand the mind of our model.

Visualizing the inner workings of a CNN on tabular data is not as straightforward as with images. Instead of looking at filter activations, which would be hard to interpret, we can use SHAP to see which features our model found most important for its decisions.

### The Whispers of the Features: SHAP Summary Plot

The plot below shows the SHAP values for each feature, revealing the magnitude and direction of their impact on the model's prediction. Each dot is a person, and the color shows the feature's value for that person. This is where our model tells us what it has learned about the stories of the passengers.

![SHAP Summary Plot](narrative_shap.png)
*The SHAP summary plot shows the importance of each feature for the model's predictions. As we saw in our exploration, being female (`Sex=1`) has a high positive impact on the prediction of survival.*

## Reflection: The Echoes of the Deep

The data tells a story of social structures, of chivalry, and of the brutal calculus of survival. Our journey through this dataset, guided by the lens of a neural network, has shown us that the fate of the passengers on the Titanic was not just a matter of chance, but a reflection of the world they lived in.

The stories of the Titanic are not just stories of the past. They are a mirror to our own world, a reminder of the inequalities that persist and the human spirit that endures. This analysis is a tribute to the souls aboard the Titanic, and a testament to the power of data to tell their stories.
