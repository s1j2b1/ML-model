

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder

# تعزل البيانات الي فيها اختلاف كبير
# مثلا طلاب جامعة بس في مجموعة غيابات اكثر عن نص و سوالف ثانية  
from sklearn.cluster import DBSCAN 
from sklearn.decomposition import PCA

from ucimlrepo import fetch_ucirepo

mushroom = fetch_ucirepo(id=73) 

# ما عندنا تارجت لان طريقته يقسم البيانات حسب التشابه
x = mushroom.data.features 
print('info:\n',x.info())

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

xE = encoder.fit_transform(x)
x = PCA(n_components=10).fit_transform(xE)

# eps=0.5     على هذي المسافة
# min_samples=5 كم قيمة حولها اذا موجود 5 انت تمام اذا لا انت ازعاج
# PCA بيحتاج نغير القيم نخليها شوي كبيرة اذا ما نستخدم 
model = DBSCAN(eps=1.1, min_samples=15)  
cl = model.fit_predict(x)

unique, counts = np.unique(cl, return_counts=True)
for l,c in zip(unique,counts):
    if l == -1:   # -1 الخوارزمية كذا تعتبرهن 'Noise' هي القيم 
        print('noise',c)
    else: print('class',l,c)

plt.scatter(x[:, 0],x[:, 1], c=cl, cmap='viridis', s=10)
plt.show()


