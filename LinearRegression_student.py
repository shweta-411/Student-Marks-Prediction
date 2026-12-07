#!/usr/bin/env python
# coding: utf-8

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error

import joblib


# In[4]:


student_data = pd.DataFrame({"study_hr":[1,2,3,4,5,6,7],"marks":[20,30,40,50,60,70,80]})


# In[5]:


student_data


# In[6]:


student_data.groupby("study_hr")["marks"].sum().plot(kind="bar")


# In[7]:


x = student_data[["study_hr"]]


# In[8]:


y = student_data[["marks"]]


# In[9]:


x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,shuffle=False)


# In[10]:


x_train 


# In[11]:


x_test


# In[12]:


model = LinearRegression()


# In[13]:


model.fit(x_train,y_train)


# In[14]:


student_data["predicte_marks"] = model.predict(x)


# In[15]:


student_data


# In[16]:


student_data.groupby("study_hr")["predicte_marks"].sum().plot()


# In[17]:


new_hr = [[9],[10],[10.5],[11]]


# In[18]:


model.predict(new_hr)


# In[20]:


joblib.dump(model,"linear_r.pkl")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




