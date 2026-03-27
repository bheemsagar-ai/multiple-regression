import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import fetch_california_housing
california=fetch_california_housing()
print(california)
print(california.keys())
print(california.target_names)
## Lets prepare the dataframe 
df=pd.DataFrame(california.data,columns=california.feature_names)
print(df.head())
df['prize']=california.target
print(df.head())
##divide indepentent data and dependent data
x=df.iloc[:,:-1]
y=df.iloc[:,-1]

print(x.shape)
print(y.shape)
#split train data and test data
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.33,random_state=10)
##standardize the train data(independent)
from sklearn.preprocessing import StandardScaler
scaler= StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
## model tranining
from sklearn.linear_model import LinearRegression
regressor= LinearRegression()
regressor.fit(x_train,y_train)
print('coefficent:',regressor.coef_)
print('intercept:',regressor.intercept_)
y_pred=regressor.predict(x_test)
print('predictiondata:',y_pred)
##performance matrix
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
print(mean_squared_error(y_test,y_pred))
print(mean_absolute_error(y_test,y_pred))
print(np.sqrt(mean_squared_error(y_test,y_pred)))
## R square and adjusted R square

from sklearn.metrics import r2_score
score=r2_score(y_test,y_pred)
print(score)
## Adjusted R square
#display adjusted R-squared
print(1 - (1-score)*(len(y_test)-1)/(len(y_test)-x_test.shape[1]-1))