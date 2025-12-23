#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File  : feature_engineering1.py
@Author: XuYaoJian
@Date  : 2024/04/15 15:06
@Desc  :
"""
import math

import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import RobustScaler, StandardScaler

from time_feature import time_features

warnings.simplefilter('ignore')

def fill_data(df):
    # 1、Dir缺失值使用后值填充 161个缺失值
    # 2、Spd、Temp缺失值使用线性插补 161个缺失值，8个缺失值
    print(df.isnull().sum())
    df['Wind_Direction'].bfill(inplace=True)
    df['Wind_Direction'] = (df['Wind_Direction'] - df['Wind_Direction'].min()) / (df['Wind_Direction'].max() - df['Wind_Direction'].min())  # 风向归一化
    df['Wind_Speed'].interpolate(inplace=True)
    df['Weather_Temperature_Celsius'].interpolate(inplace=True)
    df['Weather_Relative_Humidity'].interpolate(inplace=True)
    df['Global_Horizontal_Radiation'].interpolate(inplace=True)
    df['Diffuse_Horizontal_Radiation'].interpolate(inplace=True)
    df['Weather_Daily_Rainfall'].interpolate(inplace=True)
    df['Radiation_Global_Tilted'].interpolate(inplace=True)
    df['Power'].interpolate(inplace=True)
    if df.isnull().any().any():
        print("数据有NAN值")
    else:
        return df


def get_data(settings, path):
    print("Loading train data")
    df = pd.read_csv(path)
    print('Adding features')

    df['date'] = pd.to_datetime(df['timestamp'])
    if settings['checkpoints'] != './checkpoints/lstm/':
        data_stamp = time_features(pd.to_datetime(df['timestamp'].values), freq='1h')  # 创建有关时间衍生特征
        data_stamp = data_stamp.transpose(1, 0)
        df = pd.concat([df, pd.DataFrame(data_stamp)], axis=1)
    df = df.drop(columns=['timestamp'])

    print("data cols", df.columns)
    train_features = df.copy()
    train_targets = df['Power']
    return np.array(train_features), np.array(train_targets)