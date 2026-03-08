# fit_transform  \  fit_predict  ايش الفرق بينهن ايش معادلات التحويل مالهن


import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder

# تعزل ابيانات الي ما تشابهني
# مثلا طلاب جامعة و كم واحد عمرهم 4 سنين و حد جامعي بس حضر مرتين في السنة الخ
from sklearn.ensemble import IsolationForest  
from sklearn.decomposition import PCA

from ucimlrepo import fetch_ucirepo 

mushroom = fetch_ucirepo(id=73) 

x = mushroom.data.features 
print('info:\n',x.info())

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
xE = encoder.fit_transform(x)

# contamination=0.1 اعتبر انه 1% من البيانات شاذة ابحث عنهم و اعزلهم
model = IsolationForest(contamination=0.01 , random_state=42)  
cl = model.fit_predict(xE)

p = PCA(n_components=2)
xp = p.fit_transform(xE)

# -1 القيم الي مش شاذة
color = ['red' if point == -1 else 'blue' for point in cl]
plt.scatter(xp[:, 0],xp[:, 1], c=color, s=10)
plt.show()














