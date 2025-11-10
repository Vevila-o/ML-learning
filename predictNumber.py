# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 06:43:10 2025

@author: ze098
"""

import numpy as np
import pandas as pd
from keras.datasets import mnist #從keras引入mnist資料集

#讀取訓練集與測試集
(X_train_image, y_train_label),(X_test_image, y_test_label) = mnist.load_data()

print('資料集張量形狀:', X_train_image.shape) # shape方法顯示張量形狀
print('第一個資料樣本:\n', X_train_image[0])

#標籤格式
print('第一個資料樣本的標籤', y_train_label[0])

# 資料格式轉換
# 1. keras要求圖像資料集繪入捲機網路模型時為4階張量，最後一階代表色彩深度，
# 2. 機器學習中分類問題，[0. 0. 0. 0. 0. 1. 0. 0. 0. 0.] 代表數字5
# 目的是要執行捲積神經網路
from keras.utils import to_categorical # 匯入keras.utils工具函數庫的類別轉換工具

# 訓練集與測試集都新增一個維度、轉換編碼為one-hot
X_train = X_train_image.reshape(60000,28,28,1) #將標籤加一個維度
                #一共60000張圖片，每一張都是28x28，增加一個維度1是灰階(只有一種顏色)
X_test = X_test_image.reshape(10000,28,28,1) #將標籤加一個維度

# one-hot編碼是讓機器學習能看懂的編碼([0,1])
y_train = to_categorical(y_train_label,10)
y_test = to_categorical(y_test_label,10)

print('訓練集張量形狀:', X_train.shape)
print('第一個資料標籤:', y_train[0])

# fit擬和
# 自動預留出30%為驗證集，來驗證模型準確率
model.fit(X_train, y_train,     # 訓練集與測試集
     validation_split= 0.3,  # 部分訓練集拆分成驗證集
     epochs=5,         # 訓練次數5輪
     batch_size=128)      # 以128為批次進行訓練

# 預測結果圖片化
pred = model.predict(X_test[0].reshape(1,28,28,1))  # 預測測試集第一個資料
print(pred[0], "轉換一下格式得到: ", pred.argmax()) # 將one-hot編碼轉為數字

# 匯入繪圖工具套件
import matplotlib.pyplot as plt
plt.imshow(X_test[0].reshape(28,28), cmap='Greys')   # 輸出圖片