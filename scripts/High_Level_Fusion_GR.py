# -*- coding: utf-8 -*-
"""
Created on Tue Jan 31 14:27:40 2023

@author: bghimire2
"""

#git_version_control
#git_Check_Staging

import time
import warnings
import functools as ft
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import iqr
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import scale
from sklearn.ensemble import BaggingRegressor
from mpi4py import MPI

warnings.filterwarnings("ignore")


DATA_ROOT = Path("data")  # folder in the repo


# Print the start time
start_time = time.time()
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

VisNIR = pd.read_csv(DATA_ROOT / "VisNIR" / "VisNIR.csv",
                     usecols=lambda column: not column.startswith("Unnamed"))
VisNIR.iloc[:,1:] = np.log(1/VisNIR.iloc[:,1:])
                   
MIR = pd.read_csv(DATA_ROOT / "MIR" / "MIR.csv",
                  usecols=lambda column: not column.startswith("Unnamed"))

Data = pd.read_csv(DATA_ROOT / "XRF" / "Data.csv",
                   usecols=lambda column: not column.startswith("Unnamed"))
Labdata = pd.read_csv(DATA_ROOT / "Labdata" / "Labdata.csv",
                      usecols=lambda column: not column.startswith("Unnamed"))
Main = pd.read_csv(DATA_ROOT / "XRF" / "Main.csv",
                   usecols=lambda column: not column.startswith("Unnamed"))
Low = pd.read_csv(DATA_ROOT / "XRF" / "Low.csv",
                  usecols=lambda column: not column.startswith("Unnamed"))
High = pd.read_csv(DATA_ROOT / "XRF" / "High.csv",
                   usecols=lambda column: not column.startswith("Unnamed"))
Light = pd.read_csv(DATA_ROOT / "XRF" / "Light.csv",
                    usecols=lambda column: not column.startswith("Unnamed"))

#lab_ids= [17269, 515213, 108, 116,117, 449,450 ]
lab_ids= [17269, 515213,74623,387,386,430,17246,17304,17197,17255,17098,17147,32,33,34,35,36,54,62,63,437,438,17115,17296,17288]
Labdata=Labdata[~ (Labdata["Lab_ID"].isin (lab_ids))]
VisNIR=pd.concat([VisNIR.iloc[:,0],VisNIR.iloc[:,151:]], axis=1)
Main=Main[~ (Main["Lab_ID"].isin (lab_ids))]
Low=Low[~ (Low["Lab_ID"].isin (lab_ids))]
High=High[~ (High["Lab_ID"].isin (lab_ids))]
Light=Light[~ (Light["Lab_ID"].isin (lab_ids))]




def cleaning(X):
    Lab_ID=X.iloc[:,0]
    X=X.iloc[:,1:]
    X = X.apply(pd.to_numeric, errors='coerce')
    X[X<0]=0
    X = X.fillna(0)
    #mask = Data.astype(bool).sum(axis=0) / len(Data) ==1
    mask = (X == 0).all(axis=0)
    X = X.loc[:, ~mask]
    #X=pd.DataFrame(scale(X))
    Y=pd.concat([Lab_ID, X], axis=1)
    return Y

VisNIR=cleaning(VisNIR)
MIR=cleaning(MIR)
Labdata=cleaning(Labdata)
Main=cleaning(Main)
Low=cleaning(Low)
High=cleaning(High)
Light=cleaning(Light)
Data=cleaning(Data)

merged = Labdata.merge(VisNIR, on='Lab_ID').merge(MIR, on='Lab_ID').merge(Light, on='Lab_ID')

Labdata=Labdata[Labdata["Lab_ID"].isin (merged["Lab_ID"])]
VisNIR=VisNIR[VisNIR["Lab_ID"].isin (merged["Lab_ID"])]
MIR=MIR[MIR["Lab_ID"].isin (merged["Lab_ID"])]
Main=Main[Main["Lab_ID"].isin (merged["Lab_ID"])]
Low=Low[Low["Lab_ID"].isin (merged["Lab_ID"])]
High=High[High["Lab_ID"].isin (merged["Lab_ID"])]
Light=Light[Light["Lab_ID"].isin (merged["Lab_ID"])]
Data=Data[Data["Lab_ID"].isin (merged["Lab_ID"])]

merged=merged.reset_index(drop=True)
order =merged["Lab_ID"]

Labdata=Labdata.set_index("Lab_ID").loc[order].reset_index()
VisNIR=VisNIR.set_index("Lab_ID").loc[order].reset_index()
MIR=MIR.set_index("Lab_ID").loc[order].reset_index()
Main=Main.set_index("Lab_ID").loc[order].reset_index()
Low=Low.set_index("Lab_ID").loc[order].reset_index()
High=High.set_index("Lab_ID").loc[order].reset_index()
Light=Light.set_index("Lab_ID").loc[order].reset_index()
Data=Data.set_index("Lab_ID").loc[order].reset_index()




num_cols = VisNIR.iloc[:,1:].shape[1]
group_size = 10
averaged_data= VisNIR.iloc[:,1:].groupby(np.arange(num_cols) // group_size, axis=1).mean()
VisNIR=pd.concat([VisNIR.iloc[:,0],averaged_data], axis=1)

num_cols = MIR.iloc[:,1:].shape[1]

group_size = 10
averaged_data= MIR.iloc[:,1:].groupby(np.arange(num_cols) // group_size, axis=1).mean()
MIR=pd.concat([MIR.iloc[:,0],averaged_data], axis=1)



def scale_fun(X):
    Lab_ID=X.iloc[:,0]
    X=X.iloc[:,1:]
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(0)
    mask = (X == 0).all(axis=0)
    X = X.loc[:, ~mask]
    X=pd.DataFrame(scale(X))
    Y=pd.concat([Lab_ID, X], axis=1)
    Y.columns = Y.columns.astype(str)
    return Y


def scale_fun_notransform(X):
    return X

#Utility for modeling

#PLSR
#Accuracy_evaluations
# Define functions to evaluate accuracy measures
def plot_goof(Yobs, Ypred):
    plt.scatter(Yobs, Ypred)
    plt.ylabel('Predicted Values', fontsize=13)
    plt.xlabel('Observed Values', fontsize=13)
    plt.xlim([np.min(Yobs), np.max(Yobs)])
    plt.ylim([np.min(Yobs), np.max(Yobs)])
    xpoints = ypoints = plt.xlim()
    plt.plot(xpoints, ypoints, linestyle='--', color='red', lw=2, scalex=False, scaley=False)
    plt.show()

def goof(observed, predicted):
    cormat = np.corrcoef(observed, predicted)
    corr_xy = cormat[0, 1]
    r2 = corr_xy ** 2
    RMSE = np.sqrt(np.mean((observed - predicted) ** 2))
    bias = np.mean(predicted) - np.mean(observed)
    mx = np.mean(observed)
    my = np.mean(predicted)
    s2x = np.cov(observed)
    s2y = np.cov(predicted)
    sxy = np.mean((observed - mx) * (predicted - my))
    ccc = 2 * sxy / (s2x + s2y + (mx - my) ** 2)
    RPIQ = iqr(observed) / RMSE
    return r2, RMSE, bias, RPIQ, ccc



def optimise_pls_cv(X, y, n_comp):
    # Define PLS object
    pls = PLSRegression(n_components=n_comp)

    # Cross-validation
    y_cv = cross_val_predict(pls, X, y, cv=10)

    # Calculate scores
    r2 = r2_score(y, y_cv)
    mse = mean_squared_error(y, y_cv)

    return (y_cv, r2, mse)

def PLS_Regerssor(X,y):
    mses = []
    ncomps = np.arange(1, 31)
    for ncomp in ncomps:
        y_cv, r2, mse = optimise_pls_cv(X, y, ncomp)
        mses.append(mse)
    # select the optimum number of components
    nc_opt = np.argmin(mses)
    #print('The optimum number of components is', ncomps[nc_opt])

    # retrain the model with the optimized number of components
    pls = PLSRegression(n_components = ncomps[nc_opt])
    pls.fit(X, y)
    return (pls)

class CustomFunction:
    def fit(self, X, y):
        self.pls_model = PLS_Regerssor(X, y)
        return self

    def predict(self, X):
        # Retrieve the trained PLS model
        pls = self.pls_model
        # Use the trained PLS model to make predictions on the input data
        predictions = pls.predict(X)
        return predictions

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        pass

custom_function = CustomFunction()



def Ready_To_Model (Nutrient, Spectra_Range, Train, Test):
    Labdata_sub=Labdata[["Lab_ID",Nutrient]]
    dfs = [Labdata_sub, Spectra_Range]
    Spectra_and_Labdata = ft.reduce(lambda left, right: pd.merge(left, right, on='Lab_ID'), dfs)
    Spectra = Spectra_and_Labdata.reset_index(drop=True)
    #Spectra=Spectra_and_Labdata.iloc[:,1:]
    #Spectra=Spectra_and_Labdata.iloc[:,2:]

    Spectra_train=Spectra[Spectra["Lab_ID"].isin (Train)]
    Spectra_test=Spectra[Spectra["Lab_ID"].isin (Test)]

    X_train=Spectra_train.iloc[:,2:]
    X_test=Spectra_test.iloc[:,2:]
    y_train=Spectra_train.iloc[:,1]
    y_test=Spectra_test.iloc[:,1]
    return X_train,y_train,X_test,y_test

def pls ( Nutrient, Spectra_Range, Train, Test):
    X_train,y_train,X_test,y_test= Ready_To_Model(Nutrient,Spectra_Range,Train,Test)
    r2s = []
    mses = []
    rpds = []
    ncomps = np.arange(1,20)


    for ncomp in ncomps:
        y_cv, r2, mse = optimise_pls_cv(X_train, y_train, ncomp)
        r2s.append(r2)
        mses.append(mse)


    # select the optimum number of components
    nc_opt = np.argmin(mses)
    # print('The optimum number of components is', ncomps[nc_opt])

    # retrain the model with the optimized number of components
    pls = PLSRegression(n_components = ncomps[nc_opt])
    pls.fit(X_train, y_train)

    # Predict on the test spectra
    pls_vpred = pls.predict(X_test)

    # Plot the goodness of fit

    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ,_ = goof(y_test, np.reshape(pls_vpred,-1))
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,np.reshape(pls_vpred,-1))
    return r2,RMSE,bias,RPIQ

def pls_predict ( Nutrient, Spectra_Range, Train, Test):
    X_train,y_train,X_test,y_test= Ready_To_Model(Nutrient,Spectra_Range,Train,Test)
    r2s = []
    mses = []
    rpds = []
    ncomps = np.arange(1,20)
    for ncomp in ncomps:
        y_cv, r2, mse = optimise_pls_cv(X_train, y_train, ncomp)
        r2s.append(r2)
        mses.append(mse)
    # select the optimum number of components
    nc_opt = np.argmin(mses)
    # print('The optimum number of components is', ncomps[nc_opt])

    # retrain the model with the optimized number of components
    pls = PLSRegression(n_components = ncomps[nc_opt])
    pls.fit(X_train, y_train)

    # Predict on the test spectra
    pls_val_pred = np.reshape(pls.predict(X_train),-1)
    pls_test_pred=np.reshape(pls.predict(X_test),-1)


    return pls_val_pred, pls_test_pred, y_train,y_test


def bagpls(Nutrient, Spectra_Range, Train, Test):
    X_train,y_train,X_test,y_test= Ready_To_Model(Nutrient,Spectra_Range)
    bagging_regressor: BaggingRegressor = BaggingRegressor(base_estimator=custom_function,
                                         n_estimators=50,bootstrap_features=True, n_jobs=-1)
    # Fit the bagging regressor to the training data
    bagging_regressor.fit(X_train, y_train)

    # Use the bagging regressor to make predictions on the test data
    predictions = bagging_regressor.predict(X_test)

    r2, RMSE, bias, RPIQ, _ = goof(y_test, np.reshape(predictions,-1))
    # print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    #plot_goof(y_test,np.reshape(predictions,-1))
    return  r2, RMSE, bias, RPIQ

def ols(Nutrient, Spectra, All_data, Train, Test):
    VisNIR=All_data[0]
    MIR=All_data[1]
    Main=All_data[2]
    Low=All_data[3]
    High=All_data[4]
    Light=All_data[5]
    Data=All_data[6]
    
    if Spectra == "Spectra_LowLight":
        r2, RMSE, bias, RPIQ = ols_spectra_low_light(Nutrient,VisNIR, MIR, Low,Light, Train, Test)
    
    elif Spectra=="Refl_Spectra":
        r2, RMSE, bias, RPIQ=ols_refl_spectra(Nutrient,VisNIR,MIR,Train,Test)
        
    elif Spectra=="Spectra_Main":
        r2, RMSE, bias, RPIQ = ols_spectra_main(Nutrient,VisNIR, MIR,Main, Train, Test)
        
    elif Spectra == "Spectra_Low":
        r2, RMSE, bias, RPIQ = ols_spectra_low(Nutrient,VisNIR, MIR, Low, Train, Test)
        
    elif Spectra == "Spectra_High":
        r2, RMSE, bias, RPIQ = ols_spectra_high(Nutrient,VisNIR, MIR, High, Train, Test)
        
    elif Spectra == "Spectra_Light":
        r2, RMSE, bias, RPIQ = ols_spectra_light(Nutrient,VisNIR, MIR, Light, Train, Test)
        
    elif Spectra == "All":
        r2, RMSE, bias, RPIQ = ols_all(Nutrient,VisNIR, MIR,Main, Low,High,Light, Train, Test)
    
    elif Spectra == "Spectra_Data":
        r2, RMSE, bias, RPIQ = ols_spectra_data(Nutrient,VisNIR, MIR,Data, Train, Test)
        
        
    return r2, RMSE, bias, RPIQ

def ols_spectra_main(Nutrient,VisNIR,MIR,Main,Train,Test):
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    Main_val, Main_test, y_train, y_test = pls_predict(Nutrient, Main, Train, Test)
    model = LinearRegression()
    X = np.stack((VisNIR_val, MIR_val,Main_val),axis=1)
    model.fit(X, y_train)
    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]
    W3 = model.coef_[2]
    Final_pred = W0+W1*VisNIR_test+W2*MIR_test+W3*Main_test
    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test, Final_pred)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ

def ols_spectra_low(Nutrient,VisNIR,MIR,Low,Train,Test):
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    Low_val, Low_test, y_train, y_test = pls_predict(Nutrient, Low, Train, Test)
    model = LinearRegression()
    X = np.stack((VisNIR_val, MIR_val,Low_val),axis=1)
    model.fit(X, y_train)
    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]
    W3 = model.coef_[2]
    Final_pred = W0+W1*VisNIR_test+W2*MIR_test+W3*Low_test
    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test, Final_pred)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ

def ols_spectra_high(Nutrient,VisNIR,MIR,High,Train,Test):
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    High_val, High_test, y_train, y_test = pls_predict(Nutrient, High, Train, Test)
    model = LinearRegression()
    X = np.stack((VisNIR_val, MIR_val,High_val),axis=1)
    model.fit(X, y_train)

    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]
    W3 = model.coef_[2]

    Final_pred = W0+W1*VisNIR_test+W2*MIR_test+W3*High_test

    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test, Final_pred)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ


def ols_spectra_light(Nutrient,VisNIR,MIR,Light,Train,Test):
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    Light_val, Light_test, y_train, y_test = pls_predict(Nutrient, Light, Train, Test)
    model = LinearRegression()
    X = np.stack((VisNIR_val, MIR_val,Light_val),axis=1)
    model.fit(X, y_train)

    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]
    W3 = model.coef_[2]

    Final_pred = W0+W1*VisNIR_test+W2*MIR_test+W3*Light_test

    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test, Final_pred)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ

def ols_spectra_low_light(Nutrient,VisNIR, MIR, Low,Light, Train, Test):
    Low_val,Low_test,y_train,y_test=pls_predict(Nutrient,Low,Train,Test)
    Light_val,Light_test,y_train,y_test=pls_predict(Nutrient,High,Train, Test)
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    
    model = LinearRegression()
    X = np.stack((Low_val, Light_val,VisNIR_val,MIR_val),axis=1)
    model.fit(X, y_train)

    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]
    W3 = model.coef_[2]
    W4 = model.coef_[3]

    Final_pred = W0+W1*Low_test+W2*Light_test+W3*VisNIR_test+W4*MIR_test

    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test, Final_pred)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ

def ols_spectra_data(Nutrient,VisNIR,MIR,Data,Train,Test):
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    Data_val, Data_test, y_train, y_test = pls_predict(Nutrient, Data, Train, Test)
    model = LinearRegression()
    X = np.stack((VisNIR_val, MIR_val,Data_val),axis=1)
    model.fit(X, y_train)

    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]
    W3 = model.coef_[2]

    Final_pred = W0+W1*VisNIR_test+W2*MIR_test+W3*Data_test

    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test, Final_pred)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ


def ols_refl_spectra(Nutrient,VisNIR,MIR,Train,Test):
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    model = LinearRegression()
    X = np.stack((VisNIR_val, MIR_val),axis=1)
    model.fit(X, y_train)

    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]

    Final_pred = W0+W1*VisNIR_test+W2*MIR_test

    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test,VisNIR_test)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ


def ols_all(Nutrient,VisNIR,MIR,Main,Low,High,Light,Train,Test):
    VisNIR_val,VisNIR_test,y_train,y_test=pls_predict(Nutrient,VisNIR,Train,Test)
    MIR_val,MIR_test,y_train,y_test=pls_predict(Nutrient,MIR,Train, Test)
    Main_val, Main_test, y_train, y_test = pls_predict(Nutrient, Main, Train, Test)
    Low_val,Low_test,y_train,y_test=pls_predict(Nutrient,Low,Train,Test)
    High_val, High_test, y_train, y_test = pls_predict(Nutrient, Low, Train, Test)
    Light_val,Light_test,y_train,y_test=pls_predict(Nutrient,High,Train, Test)
    model = LinearRegression()
    X = np.stack((VisNIR_val, MIR_val,Main_val,Low_val,High_val,Light_val),axis=1)
    model.fit(X, y_train)
    W0 = model.intercept_
    W1 = model.coef_[0]
    W2 = model.coef_[1]
    W3 = model.coef_[2]
    W4 = model.coef_[3]
    W5 = model.coef_[4]
    W6 = model.coef_[5]
    Final_pred = W0+W1*VisNIR_test+W2*MIR_test+W3*Main_test+W4*Low_test+W5*High_test+W6*Light_test
    # Obtain the goodness of fit measures
    r2, RMSE, bias, RPIQ, _ = goof(y_test, Final_pred)
    print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    plot_goof(y_test,Final_pred)
    return r2, RMSE, bias, RPIQ




def calculate_R2(i,j,nutrient, Spectra, All_data, Train, Test):
    if nutrient == "Mehlich P-III ppm P":
        lab_ids= [17269, 515213, 108, 116,117, 449,450 ]
        Train=Train[~ (Train.isin (lab_ids))]
        Test = Test[~ (Test.isin(lab_ids))]
    Transform= "Scaled"
    print(Spectra)
    R2, RMSE, bias, RPIQ = ols(nutrient,Spectra,All_data, Train, Test)
    
    result=[{"iteration": i,"Transform": Transform, "Model": "pls","Nutrient":nutrient, "Spectra": Spectra, "R2": R2, "RMSE": RMSE, "bias": bias, "RPIQ": RPIQ}]
    return pd.DataFrame(result)

# calculate_R2(0,1,"nutrient", "Spectra", All_data, Train, Test)


Results=Results_combine=pd.DataFrame(columns=["Transform", "Model","Nutrient", "Spectra", "R2","RMSE","bias","RPIQ"]) 
nutrients = ["Magnesium ppm Mg", "Calcium ppm Ca", "Potassium ppm K", "Nitrate-N ppm N", "Mehlich P-III ppm P"]


dfs = {'Main': Main, 'Low': Low, 'High': High, 'Light': Light, 'Data': Data, 'VisNIR': VisNIR, 'MIR': MIR}




        
        
import traceback
from mpi4py import MPI

import cProfile

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
print(rank)

scaled_dfs = {key: scale_fun(df) for key, df in dfs.items()}
i = 1
j = 0



def calculate_R2_parallel(args):
    # i, j, nutrient, name, df, Train, Test = (i, j, nutrient, "Spectra_LowLight", All_data, Train, Test)
    i, j, nutrient, name, df, Train, Test =args

    # Print the start time
    start_time = time.time()
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}",name)
    result = calculate_R2(i, j, nutrient, name, df, Train, Test)
    print (name)
    end_time = time.time()
    print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}",name)
    return result

if __name__ == '__main__':
    num_iterations = 34
    # num_iterations = 1
   
    for iteration in range(num_iterations):
        Train, Test = train_test_split(Labdata["Lab_ID"], test_size=0.3, random_state=iteration)
        Train1, Test1 = train_test_split(Labdata["Lab_ID"], test_size=0.3, random_state=iteration+17)
        Train2, Test2 = train_test_split(Labdata["Lab_ID"], test_size=0.3, random_state=iteration+34)
        
        
        All_data=(scaled_dfs["VisNIR"],scaled_dfs["MIR"],scaled_dfs["Main"],scaled_dfs["Low"],scaled_dfs["High"],scaled_dfs["Light"],scaled_dfs["Data"])
             

        for nutrient in nutrients:
            if rank == 0:
                args=[
                      (iteration, j, nutrient, "Refl_Spectra", All_data, Train, Test),
                      (iteration, j, nutrient, "Spectra_Main", All_data, Train, Test),
                      (iteration, j, nutrient, "Spectra_Low", All_data, Train, Test),
                      (iteration, j, nutrient, "Spectra_High", All_data, Train, Test),
                      (iteration, j, nutrient, "Spectra_Light", All_data, Train, Test),
                      (iteration, j, nutrient, "Spectra_Data", All_data, Train, Test),
                      (iteration, j, nutrient, "Spectra_LowLight", All_data, Train, Test),
                      (iteration, j, nutrient, "All", All_data, Train, Test),
                     
                      ((iteration+34), j, nutrient, "Refl_Spectra", All_data, Train1, Test1),
                      ((iteration+34), j, nutrient, "Spectra_Main", All_data, Train1, Test1),
                      ((iteration+34), j, nutrient, "Spectra_Low", All_data, Train1, Test1),
                      ((iteration+34), j, nutrient, "Spectra_High", All_data, Train1, Test1),
                      ((iteration+34), j, nutrient, "Spectra_Light", All_data, Train1, Test1),
                      ((iteration+34), j, nutrient, "Spectra_Data", All_data, Train1, Test1),
                      ((iteration+34), j, nutrient, "Spectra_LowLight", All_data, Train1, Test1),
                      ((iteration+34), j, nutrient, "All", All_data, Train1, Test1),
                    
                      ((iteration+68), j, nutrient, "Refl_Spectra", All_data, Train2, Test2),
                      ((iteration+68), j, nutrient, "Spectra_Main", All_data, Train2, Test2),
                      ((iteration+68), j, nutrient, "Spectra_Low", All_data, Train2, Test2),
                      ((iteration+68), j, nutrient, "Spectra_High", All_data, Train2, Test2),
                      ((iteration+68), j, nutrient, "Spectra_Light", All_data, Train2, Test2),
                      ((iteration+68), j, nutrient, "Spectra_Data", All_data, Train2, Test2),
                      ((iteration+68), j, nutrient, "Spectra_LowLight", All_data, Train2, Test2),
                      ((iteration+68), j, nutrient, "All", All_data, Train2, Test2)
                     ]


            else:
                args = None

            # Scatter arguments to each worker process
            nutrient_args = comm.scatter(args, root=0)

            # Start profiling
            
            #result = calculate_R2_parallel(nutrient_args)

            result = calculate_R2_parallel(nutrient_args)

            # Gather results from each worker process
            results_unique = comm.gather(result, root=0)
            if rank == 0:
                Results = pd.concat(results_unique)
                Results_combine=Results_combine.append(Results)
                Results_combine.to_csv("Results_Highlevelfusion_Granger Ramanathan_100.csv")
               

        

    if rank == 0:  
        end_time = time.time()
        print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
