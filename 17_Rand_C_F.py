


import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import cross_val_score, train_test_split, cross_validate
from sklearn.metrics import classification_report , confusion_matrix , ConfusionMatrixDisplay , accuracy_score
from sklearn.preprocessing import OneHotEncoder
from ucimlrepo import fetch_ucirepo 
from sklearn.tree import  plot_tree
# يعمل عدة اشجار مختلفة بتقسيمات مختلفة 
# يعطي البيانات الجديدة لكل شجرة و يشوف الاغلبية
# تخلصنا من امكانية الوصول للافر فتنج
from sklearn.ensemble import RandomForestClassifier


mushroom = fetch_ucirepo(id=73) 

# data (as pandas dataframes) 
x = mushroom.data.features 
y = mushroom.data.targets 


print('info:\n',x.info())
print('x.head:\n',x.head())
print('y.head:\n',y.head())
print('columns:\n',x.columns)

x = x[~x.isin(['?']).any(axis=1)]
y = y.loc[x.index]  
x = x.drop('stalk-root', axis=1)
y = y['poisonous'].map({'e':0, 'p':1}) 

encoder = OneHotEncoder(sparse_output=False, handle_unknown= 'ignore')
x = encoder.fit_transform(x)

# n_estimators=100 
model = RandomForestClassifier(n_estimators=50, max_depth=5)

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model.fit(X_train,y_train)
y_pred = model.predict(X_test) 

print(accuracy_score(y_test,y_pred)*100)

report = classification_report(y_test,y_pred)  # "logist" طريقة احتساب الخطا في 
print('report:\n',report)

cm = confusion_matrix(y_test,y_pred)
print('cm:\n',cm)

# "ConfusionMatrixDisplay" جدول يوضح أداء النموذج برسم واضح بالألوان
ConfusionMatrixDisplay(cm, display_labels=model.classes_).plot(cmap='Blues')
print('model.classes_:\n',model.classes_)
plt.title('ConfusionMatr')
plt.show()

plot_tree(model.estimators_[0], class_names=['E','P'], fontsize=8)
plt.show()


scores = cross_validate(model,x,y , cv=5, scoring='accuracy', return_estimator= True)
print(scores['test_score']*100,'mean:', np.mean(scores['test_score'])*100)
traind_model = scores['estimator'][0]

plot_tree(traind_model.estimators_[5], filled=True, class_names=['E','P'], fontsize=8)
plt.show()























