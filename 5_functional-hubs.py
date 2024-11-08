# %% 

import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd 

from scipy.io import loadmat
import matplotlib.ticker as mticker
import networkx as nx

from scipy.stats import ttest_ind
from scipy.stats import f_oneway

# %% 

# Import regions name 

df_rois = pd.read_csv("ROIs.csv", index_col=[0])

# %% 

# Load PLV matrices 

PLV = np.load('plv.npy')

# %% 

# Calculate for each subject : 

hubs = np.zeros((69,3))


for subject in range(69):
    
    G = nx.from_numpy_array(PLV[0,subject])
    
    a = sorted(G.degree(weight='weight'), key=lambda x:-x[1])
    
    hubs[subject, 0] = a[0][0]
    hubs[subject, 1] = a[1][0]
    hubs[subject, 2] = a[2][0]

# %% 

N_nodal = np.zeros(64)

for region in range(64):
     
    N_nodal[region] = (hubs == region).sum()/64

# %%

order = N_nodal.argsort()

# %%

for i in range(48,64):
    if order[i] < 32:
        color = 'r'
    else: color = 'b'
    plt.barh(i, N_nodal[order[i]], color=color)

plt.legend(["Gyri", "Sulci"])
plt.xlim([0, 0.7])

regions_abrv= []
for i in range(48, 64):
    regions_abrv.append(df_rois.iloc[order[i], 1])

plt.yticks(np.arange(48,64), regions_abrv)

# %%
