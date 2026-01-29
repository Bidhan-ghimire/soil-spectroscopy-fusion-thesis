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
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import iqr
from mpi4py import MPI
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.preprocessing import scale

import warnings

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




def pc_transform (Data, Train, Test):
    pca= PCA (n_components=40)
    Spectra=Data
    Spectra_train=Spectra[Spectra["Lab_ID"].isin (Train)]
    Spectra_test=Spectra[Spectra["Lab_ID"].isin (Test)]
    X_train_labids=Spectra_train.iloc[:,0].reset_index(drop=True)
    X_test_labids=Spectra_test.iloc[:,0].reset_index(drop=True)
    X_train=Spectra_train.iloc[:,1:].reset_index(drop=True)
    X_test=Spectra_test.iloc[:,1:].reset_index(drop=True)
    pca.fit(X_train)
    X_train_pca=pca.transform(X_train)
    X_test_pca=pca.transform(X_test)
    Spectra_train_pca=pd.concat([X_train_labids,pd.DataFrame(X_train_pca)], axis=1)
    Spectra_test_pca=pd.concat([X_test_labids,pd.DataFrame(X_test_pca)], axis=1)
    order_train=Spectra_train_pca["Lab_ID"]
    order_test=Spectra_test_pca["Lab_ID"]
    Spectra_train_pca=Spectra_train_pca.set_index("Lab_ID").loc[order_train]
    Spectra_test_pca=Spectra_test_pca.set_index("Lab_ID").loc[order_test]
    Spectra_pca=pd.concat([Spectra_train_pca, Spectra_test_pca], axis=0)
    Spectra_pca=Spectra_pca.sort_index()
    Spectra_pca=Spectra_pca.reset_index()
    Spectra_pca=pd.DataFrame(Spectra_pca)
    print(Spectra_pca.shape)
    Spectra_pca.columns = Spectra_pca.columns.astype(str)
    return Spectra_pca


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
    max_comps=Spectra_Range.shape[1]
    ncomps = np.arange(1,max_comps)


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
    #plot_goof(y_test,np.reshape(pls_vpred,-1))
    return r2,RMSE,bias,RPIQ

def bagpls(Nutrient, Spectra_Range, Train, Test):
    X_train,y_train,X_test,y_test= Ready_To_Model(Nutrient,Spectra_Range)
    bagging_regressor = BaggingRegressor(base_estimator=custom_function,
                                         n_estimators=50,bootstrap_features=True, n_jobs=-1)
    # Fit the bagging regressor to the training data
    bagging_regressor.fit(X_train, y_train)

    # Use the bagging regressor to make predictions on the test data
    predictions = bagging_regressor.predict(X_test)

    r2, RMSE, bias, RPIQ, _ = goof(y_test, np.reshape(predictions,-1))
    # print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
    #plot_goof(y_test,np.reshape(predictions,-1))
    return  r2, RMSE, bias, RPIQ

def calculate_R2(i,j,nutrient, Spectra, scaled_df, Train, Test):
     #lab_ids= [17269, 515213, 108, 116,117, 449,450 ]
    if nutrient == "Mehlich P-III ppm P":
        lab_ids= [17269, 515213, 108, 116,117, 449,450 ]
        scaled_df=scaled_df[~ (scaled_df["Lab_ID"].isin (lab_ids))]
        
    Transform="Not_Scaled"
    R2, RMSE, bias, RPIQ = pls(nutrient, scaled_df,Train,Test)
    result=[{"iteration": i,"Transform": Transform, "Model": "pls","Nutrient":nutrient, "Spectra": Spectra, "R2": R2, "RMSE": RMSE, "bias": bias, "RPIQ": RPIQ}]
    Results_inside = pd.DataFrame(result)
    # Results_inside = [1]
        

        
    return Results_inside

def plsr_transform (Nutrient,Spectra_Range, Train, Test):    
    X_train,y_train,X_test,y_test,X_train_labids,X_test_labids= Ready_To_Model_pls (Nutrient,Spectra_Range,Train,Test)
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

    X_train_pca=pls.transform(X_train)
    X_test_pca=pls.transform(X_test)
    Spectra_train_pca=pd.concat([X_train_labids,pd.DataFrame(X_train_pca)], axis=1)
    Spectra_test_pca=pd.concat([X_test_labids,pd.DataFrame(X_test_pca)], axis=1)
    order_train=Spectra_train_pca["Lab_ID"]
    order_test=Spectra_test_pca["Lab_ID"]
    Spectra_train_pca=Spectra_train_pca.set_index("Lab_ID").loc[order_train]
    Spectra_test_pca=Spectra_test_pca.set_index("Lab_ID").loc[order_test]
    Spectra_pca=pd.concat([Spectra_train_pca, Spectra_test_pca], axis=0)
    Spectra_pca=Spectra_pca.sort_index()
    Spectra_pca=Spectra_pca.reset_index()
    Spectra_pca=pd.DataFrame(Spectra_pca)
    print(Spectra_pca.shape)
    Spectra_pca.columns = Spectra_pca.columns.astype(str)
    return Spectra_pca


def Ready_To_Model_pls (Nutrient, Spectra_Range, Train, Test):
    Labdata_sub=Labdata[["Lab_ID",Nutrient]]
    dfs = [Labdata_sub, Spectra_Range]
    Spectra_and_Labdata = ft.reduce(lambda left, right: pd.merge(left, right, on='Lab_ID'), dfs)
    Spectra = Spectra_and_Labdata.reset_index(drop=True)
    #Spectra=Spectra_and_Labdata.iloc[:,1:]
    #Spectra=Spectra_and_Labdata.iloc[:,2:]

    Spectra_train=Spectra[Spectra["Lab_ID"].isin (Train)]
    Spectra_test=Spectra[Spectra["Lab_ID"].isin (Test)]

    X_train=Spectra_train.iloc[:,2:].reset_index(drop=True)
    X_test=Spectra_test.iloc[:,2:].reset_index(drop=True)
    y_train=Spectra_train.iloc[:,1].reset_index(drop=True)
    y_test=Spectra_test.iloc[:,1].reset_index(drop=True)
    X_train_labids=Spectra_train.iloc[:,0].reset_index(drop=True)
    X_test_labids=Spectra_test.iloc[:,0].reset_index(drop=True)
    
    return X_train,y_train,X_test,y_test,X_train_labids,X_test_labids


        
lab_ids= [17269, 515213]
Labdata=Labdata[~ (Labdata["Lab_ID"].isin (lab_ids))]

Results=Results_combine=pd.DataFrame(columns=["Transform", "Model","Nutrient", "Spectra", "R2","RMSE","bias","RPIQ"])

nutrients = ["Magnesium ppm Mg", "Calcium ppm Ca", "Potassium ppm K", "Nitrate-N ppm N", "Mehlich P-III ppm P"]
# nutrients = ["Magnesium ppm Mg"]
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
    i, j, nutrient, name, df, Train, Test = args
    
    # Print the start time
    start_time = time.time()
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}",name)
    
    

    result = calculate_R2(i, j, nutrient, name, df, Train, Test)
    
    print (name)
    end_time = time.time()
    print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}",name)

    return result

if __name__ == '__main__':
    num_iterations = 100

    for iteration in range(num_iterations):
        
        Train,Test = train_test_split(Labdata["Lab_ID"], test_size=0.3, random_state=iteration)

     
       

        for nutrient in nutrients:
                    
            dfs = {'Main': Main, 'Low': Low, 'High': High, 'Light' : Light,'VisNIR': VisNIR, 'MIR': MIR, 'Data' : Data }
            dfs_PC = {key: plsr_transform(nutrient,df, Train, Test) for key, df in dfs.items()} 
            Main_PC=dfs_PC["Main"]
            Low_PC=dfs_PC["Low"]
            High_PC=dfs_PC["High"]
            Light_PC=dfs_PC["Light"]
            Data_PC=dfs_PC["Data"]
            VisNIR_PC=dfs_PC["VisNIR"]
            MIR_PC=dfs_PC["MIR"]




            Low_Light_PC = pd.merge(Low_PC, Light_PC, on="Lab_ID")
            XRF_PC = pd.merge(Low_PC, Light_PC, on="Lab_ID")
            XRF_PC = pd.merge(XRF_PC, High_PC, on="Lab_ID")
            XRF_PC = pd.merge(XRF_PC, Main_PC, on="Lab_ID")
            XRF_Data_PC = pd.merge(XRF_PC, Data_PC, on="Lab_ID")
            Spectra_PC=pd.merge(VisNIR_PC,MIR_PC, on="Lab_ID")
            Spectra_Main_PC = pd.merge(Spectra_PC, Main_PC,on="Lab_ID")
            Spectra_Low_PC = pd.merge(Spectra_PC, Low_PC,on="Lab_ID")
            Spectra_High_PC = pd.merge(Spectra_PC, High_PC,on="Lab_ID")
            Spectra_Light_PC = pd.merge(Spectra_PC, Light_PC,on="Lab_ID")
            Spectra_Data_PC = pd.merge(Spectra_PC, Data_PC,on="Lab_ID")
            Spectra_LowLight_PC = pd.merge(Spectra_PC, Low_Light_PC,on="Lab_ID")
            All_PC = pd.merge(Spectra_PC, XRF_PC,on="Lab_ID")
            
            if rank == 0:
                args = [ 
                        (iteration, j, nutrient, "XRF_PLSR", XRF_PC, Train, Test),
                       (iteration, j, nutrient, "XRF_Data_PLSR", XRF_Data_PC, Train, Test),
                         (iteration, j, nutrient, "Refl_Spectra_PLSR", Spectra_PC, Train, Test),
                       (iteration, j, nutrient, "Spectra_Main_PLSR", Spectra_Main_PC, Train, Test),
                        (iteration, j, nutrient, "Spectra_Low_PLSR", Spectra_Low_PC, Train, Test),
                       (iteration, j, nutrient, "Spectra_High_PLSR", Spectra_High_PC, Train, Test),
                       (iteration, j, nutrient, "Spectra_Light_PLSR", Spectra_Light_PC, Train, Test),
                       (iteration, j, nutrient, "Spectra_Data_PLSR", Spectra_Data_PC, Train, Test),
                       (iteration, j, nutrient, "Spectra_LowLight_PLSR", Spectra_LowLight_PC, Train, Test),
                        (iteration, j, nutrient, "All_PLSR", All_PC, Train, Test)]

            else:
                args = None

            # Scatter arguments to each worker process
            nutrient_args = comm.scatter(args, root=0)

            # Start profiling
            
            result = calculate_R2_parallel(nutrient_args)
            
            
            # Gather results from each worker process
            results_unique = comm.gather(result, root=0)
            if rank == 0:
                Results = pd.concat(results_unique)
                Results_combine=Results_combine.append(Results)
                Results_combine.to_csv("Results_Mid_Level_Fusion_PLSR_100.csv")
                print("End")

        

        if rank == 0:  
            print("End2")
            end_time = time.time()
            print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
