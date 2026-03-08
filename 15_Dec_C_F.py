

import numpy as np # np.mean(score) 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split, cross_validate
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# DecisionTreeClassifier  خوارزمية الشجرة 
from sklearn.tree import DecisionTreeClassifier, plot_tree

data = pd.read_csv('D:\..csv')
data['Sleep_Hours'] = [6,  5,  7,  8, 6, 6, 7, 5, 4, 6, 7, 6, 6, 8, 7]
data['Passed'] = data['Final_Grade'] >= 60 # Claasification

x = data[['Hours_Studied','Sleep_Hours']]
y = data['Passed']

# 1) model 2) Spilt for data (train test split and cross val) then train amd test (predict)

model = DecisionTreeClassifier(max_depth=3)

score = cross_validate(model, x, y, cv = 3, return_estimator=True)
print(score['test_score']*100, np.mean(score['test_score'])*100)
trained_model = score['estimator'][0]
plot_tree(trained_model, feature_names=x.columns,class_names=['Fail','Pass'],filled=True)
plt.show()

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)
model.fit(xtrain, ytrain)

yPredict = model.predict(xtest)

print(accuracy_score(ytest, yPredict)*100)
plot_tree(model, feature_names=x.columns,class_names=['Fail','Pass'],filled=True)

plt.title('Decision Tree')
plt.show()


