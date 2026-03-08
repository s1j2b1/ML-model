# 25 كيف يعتمد الاحسن \ 


import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder

from sklearn.cluster import KMeans   # تعتمد على اختيار مراكز للبيانات 
from sklearn.decomposition import PCA


from ucimlrepo import fetch_ucirepo 

mushroom = fetch_ucirepo(id=73) 

# ما عندنا تارجت لان طريقته يقسم البيانات حسب التشابه
x = mushroom.data.features
print('info:\n',x.info())
print('x.head:\n',x.head())
print('columns:\n',x.columns)

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
x = encoder.fit_transform(x)

# n_clusters=2 الداتا كم صنف تقسمها 
# n_init=10    التقسيم حسب الاقرب
# n_init=10    جرب اخذ 10 مرات مراكز عشوائية و اعتمد الاحسن
# random_state=42 تختار المركز عشوائي
model = KMeans(n_clusters=2, random_state=42, n_init=10)
cl = model.fit_predict(x)


plt.figure(figsize=(8,5))
plt.scatter(x[:, 0],x[:, 1], c=cl, cmap='viridis', s=40)
plt.title('Kmeans')
# plt.show()

# n_components كم صنف موجود اشان احافظ على البعد بينهم
p  = PCA(n_components=2) # تظغط البيانات لانهن واجد متباعدات
xp = p.fit_transform(x)

plt.figure(figsize=(8,5))
plt.scatter(xp[:, 0],xp[:, 1], c=cl, cmap='viridis', s=10)
plt.title('xp_Kmeans')
plt.show()


