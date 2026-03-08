
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler   
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import  accuracy_score, ConfusionMatrixDisplay, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier # المسافة بين نقطتين √(x1-x2)**2 + (y1-y2)**2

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
y = data['passed']                                        # التارجت

scaler = MinMaxScaler()  
x_scaled = scaler.fit_transform(x)




# الطريقة1
# طريقة عملها تقسم البيانات على حسب الاقرب لكل قيمة و نححد عدد الجيران
# "passed" و عدد العناصر على حسب كم عنصر معنا في 
model_split = KNeighborsClassifier(n_neighbors=4)

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# هنا ما يعمل تدريب لان الخوارزمية ما تشتغل على التنبؤ
# هنا فقط يحفظ البيانات و النتيجة
model_split.fit(X_train,y_train)     
 
# هنا كل قيمة يبحثلها عن اقرب 4 قيم لها يشوف ايش نتيج اغلبهن
y_pred = model_split.predict(X_test) 

print('accuracy_score:\n',accuracy_score(y_test,y_pred)*100)

cm = confusion_matrix(y_test,y_pred)
print('cm:\n',cm)

# "ConfusionMatrixDisplay" جدول يوضح أداء النموذج برسم واضح بالألوان
ConfusionMatrixDisplay(cm, display_labels=model_split.classes_).plot(cmap='Blues')
plt.title('ConfusionMatr')
plt.show()

# الطريقة2
model_cross = KNeighborsClassifier()
scores = cross_val_score(model_cross, x_scaled,y , cv=4) # scoring= 'accuracy' حاجة جديدة
print('score:\n',scores)  # الدقة في كل جولة
print(scores,'mean_accuracy:', np.mean(scores)*100)





























