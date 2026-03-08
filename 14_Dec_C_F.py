# 39 \ 30 \ 34 \ 38 \ 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split, cross_validate
from sklearn.metrics import accuracy_score

# DecisionTreeClassifier  خوارزمية الشجرة 
from sklearn.tree import DecisionTreeClassifier, plot_tree

Studied = {
    'Hours_Studied': [12, 12, 14, 15, 8, 7, 6, 2, 2, 3, 4.5, 5, 3.5, 15, 16],
    'Sleep_Hours':   [6,  5,  7,  8, 6, 6, 7, 5, 4, 6, 7, 6, 6, 8, 7],
    'Final_Grade':   [96, 95, 98, 98, 90, 89, 85, 30, 30, 50, 55, 60, 55, 98, 99]
}

data = pd.DataFrame(Studied)
print(data.head())
print(data.isnull().sum())

data['passed'] = data['Final_Grade'] >= 60 
print(data.head())

x = data[['Hours_Studied','Sleep_Hours','Final_Grade']]   # بيانات التدريب 
y = data['passed']   

# max_depth=3 كم مرة تتقسم اذا ما موجودة بسقسم دام ممكن يقسم و كذا ممكن يدخلنا في اوفر فتنج
model = DecisionTreeClassifier(max_depth=3, random_state=24)  # ابحث افهمها و افهم المعادلة

# الطريقة1
 #, return_estimator= True ابحث
scores = cross_validate(model,x,y , cv=5, scoring='accuracy', return_estimator= True)
print('score:\n',scores)  # الدقة في كل جولة
print(scores['test_score']*100,'mean:', np.mean(scores['test_score'])*100)
traind_model = scores['estimator'][0]   # ليش عملناها مو فاهم
# plot_tree(traind_model, feature_names=x.columns, class_names=['fail','pass'],filled=True)

# الطريقة2
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model.fit(X_train,y_train)
y_pred = model.predict(X_test) 

print('accuracy_score:\n',accuracy_score(y_test,y_pred)*100)

# feature_names=x.columns     
# class_names=['fail','pass']  
# filled=True                 يعبيهم الوان
plot_tree(model, feature_names=x.columns,class_names=['fail','pass'],filled=True) # افهمها
plt.show()
















