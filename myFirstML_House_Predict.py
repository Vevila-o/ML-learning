# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 04:08:35 2025

@author: ze098
"""

import pandas as pd 
df_housing = pd.read_csv("https://raw.githubusercontent.com/huangjia2019/house/master/house.csv")
df_housing.head()
X = df_housing.drop("median_house_value", axis =1) #特徵集
y = df_housing.median_house_value #標籤集
##訓練資料
from sklearn.model_selection import train_test_split #sklearn工具函數庫
#train訓練資料集 test測試資料集
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size= 0.2, random_state=0) #80%給機器訓練資料集，猜測另外20%的地區房價，而原本的20%資料當作不知道來測試機器預測準不準

##機器訓練
from sklearn.linear_model import LinearRegression #線性回歸演算法模型
model = LinearRegression() #確定模型為線性回歸演算法
model.fit(X_train,y_train) #使用訓練資料集來訓練機器，擬和(找到最佳的函數來模擬訓練集的特徵與標籤關係)函數，fit是訓練方法
#成功運行完fit方法後，學習到的函數已存取在機器中，使用model的predict方來對測試集來進行預測
y_pred = model.predict(X_test) #預測驗證集的y值(標籤集)
print('房價的真值(測試集)', y_test)
print('房價的預測值(測試集)', y_pred)
#評分該該預測值
print("給預測評分:", model.score(X_test, y_test)) #產出為r2分數，越接近1越好
## 機器學習函數
import matplotlib.pyplot as plt
#散點圖家庭中位數跟房價中位數的分布關係
plt.scatter(X_test.median_income, y_test, color ='brown')
#劃出回歸函數(特徵到預測標籤)
plt.plot(X_test.median_income, y_pred, color ='green', linewidth = 1)
plt.xlabel("Median Income")
plt.ylabel("Median House v")
plt.show() #顯示房價學習跟機系學習的函數模型圖