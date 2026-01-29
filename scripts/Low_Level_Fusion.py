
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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import iqr

from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.preprocessing import scale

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
    # print('PLSR - R2: %0.3f, RMSE: %0.3f, bias: %0.3f, RPIQ:%0.3f' %(r2, RMSE, bias, RPIQ))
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
    Transform="scaled"    
    R2, RMSE, bias, RPIQ = pls(nutrient, scaled_df,Train,Test)
    result=[{"iteration": i,"Transform": Transform, "Model": "pls","Nutrient":nutrient, "Spectra": Spectra, "R2": R2, "RMSE": RMSE, "bias": bias, "RPIQ": RPIQ}]
    Results_inside = pd.DataFrame(result)
        # Results_inside = [1]
        
 
        
    return Results_inside
        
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
    num_iterations = 50

    for iteration in range(num_iterations):
        Train, Test = train_test_split(Labdata["Lab_ID"], test_size=0.3, random_state=iteration)
        Train1, Test1 = train_test_split(Labdata["Lab_ID"], test_size=0.3, random_state=iteration+50)
      
       
        
        Low_Light = pd.merge(scaled_dfs["Low"], scaled_dfs["Light"], on="Lab_ID")
        XRF = pd.merge(scaled_dfs["Low"], scaled_dfs["Light"], on="Lab_ID")
        XRF = pd.merge(XRF, scaled_dfs["High"], on="Lab_ID")
        XRF = pd.merge(XRF, scaled_dfs["Main"], on="Lab_ID")
        XRF_Data = pd.merge(XRF, scaled_dfs["Data"], on="Lab_ID")
        Spectra=pd.merge(scaled_dfs["VisNIR"],scaled_dfs["MIR"], on="Lab_ID")
        Spectra_Main = pd.merge(Spectra, scaled_dfs["Main"],on="Lab_ID")
        Spectra_Low = pd.merge(Spectra, scaled_dfs["Low"],on="Lab_ID")
        Spectra_High = pd.merge(Spectra, scaled_dfs["High"],on="Lab_ID")
        Spectra_Light = pd.merge(Spectra, scaled_dfs["Light"],on="Lab_ID")
        Spectra_Data = pd.merge(Spectra, scaled_dfs["Data"],on="Lab_ID")
        Spectra_LowLight = pd.merge(Spectra, Low_Light,on="Lab_ID")
        All = pd.merge(Spectra, XRF,on="Lab_ID")
       

        for nutrient in nutrients:
            if rank == 0:
                args = [ (iteration, j, nutrient, "Main", scaled_dfs["Main"], Train, Test),
                    (iteration, j, nutrient, "Low", scaled_dfs["Low"], Train, Test),
                     (iteration, j, nutrient, "High", scaled_dfs["High"], Train, Test),
                       (iteration, j, nutrient, "Light", scaled_dfs["Light"], Train, Test),
                       (iteration, j, nutrient, "Low_Light", Low_Light, Train, Test),
                        (iteration, j, nutrient, "Data", scaled_dfs["Data"], Train, Test),
                       (iteration, j, nutrient, "XRF", XRF, Train, Test),
                       (iteration, j, nutrient, "XRF_Data", XRF_Data, Train, Test),
                       (iteration, j, nutrient, "VisNIR", scaled_dfs["VisNIR"], Train, Test),
                         (iteration, j, nutrient, "MIR", scaled_dfs["MIR"], Train, Test),
                         (iteration, j, nutrient, "Refl_Spectra", Spectra, Train, Test),
                       (iteration, j, nutrient, "Spectra_Main", Spectra_Main, Train, Test),
                     (iteration, j, nutrient, "Spectra_Low", Spectra_Low, Train, Test),
                       (iteration, j, nutrient, "Spectra_High", Spectra_High, Train, Test),
                       (iteration, j, nutrient, "Spectra_Light", Spectra_Light, Train, Test),
                       (iteration, j, nutrient, "Spectra_Data", Spectra_Data, Train, Test),
                       (iteration, j, nutrient, "Spectra_LowLight", Spectra_LowLight, Train, Test),
                        (iteration, j, nutrient, "All", All, Train, Test),
                        (iteration+50, j, nutrient, "Main", scaled_dfs["Main"], Train1, Test1),
                    (iteration+50, j, nutrient, "Low", scaled_dfs["Low"], Train1, Test1),
                     (iteration+50, j, nutrient, "High", scaled_dfs["High"], Train1, Test1),
                       (iteration+50, j, nutrient, "Light", scaled_dfs["Light"], Train1, Test1),
                       (iteration+50, j, nutrient, "Low_Light", Low_Light, Train1, Test1),
                        (iteration+50, j, nutrient, "Data", scaled_dfs["Data"], Train1, Test1),
                       (iteration+50, j, nutrient, "XRF", XRF, Train1, Test1),
                       (iteration+50, j, nutrient, "XRF_Data", XRF_Data, Train1, Test1),
                       (iteration+50, j, nutrient, "VisNIR", scaled_dfs["VisNIR"], Train1, Test1),
                         (iteration+50, j, nutrient, "MIR", scaled_dfs["MIR"], Train1, Test1),
                         (iteration+50, j, nutrient, "Refl_Spectra", Spectra, Train1, Test1),
                       (iteration+50, j, nutrient, "Spectra_Main", Spectra_Main, Train1, Test1),
                     (iteration+50, j, nutrient, "Spectra_Low", Spectra_Low, Train1, Test1),
                       (iteration+50, j, nutrient, "Spectra_High", Spectra_High, Train1, Test1),
                       (iteration+50, j, nutrient, "Spectra_Light", Spectra_Light, Train1, Test1),
                       (iteration+50, j, nutrient, "Spectra_Data", Spectra_Data, Train1, Test1),
                       (iteration+50, j, nutrient, "Spectra_LowLight", Spectra_LowLight, Train1, Test1),
                        (iteration+50, j, nutrient, "All", All, Train1, Test1)]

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
                Results_combine.to_csv("Results_lowlevelfusion_100.csv")
                print("End")

        

        if rank == 0:  
            print("End2")
            end_time = time.time()
            print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
