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

# %% 
from Utilities.synchfunc import Phase, phase_coherence, Phase_new
from Utilities import StatisticalSignificance as stsg



# %% Import data 

df_term = pd.read_csv("2_term_coeff.csv", index_col=[0])
df_preterm = pd.read_csv("2_preterm_coeff.csv", index_col=[0])
df_preterm_preterm = pd.read_csv("2_preterm_preterm_coeff.csv", index_col=[0])

# %%
# Import regions name 

df_rois = pd.read_csv("ROIs.csv", index_col=[0])


# %% 

bold_signals = np.zeros((3, 69, 64, 2300))

# %% Load BOLD signals

data_frames = [df_term,df_preterm,df_preterm_preterm]

for i, df in enumerate(data_frames):

    for ind in df.index: 
        
        subject = df.loc[ind, 'participant_id']
        session = df.loc[ind, 'session_id']
        filename = "data/mean_signals2/sub-{}_ses-{}_mean_signal.mat".format(subject, session)

        bold_signals[i,ind] = loadmat(filename)['mean_signal']



# %%

freq = [0.02, 0.1]
Ph = np.zeros((3,69,64,2300))

data_frames = [df_term,df_preterm,df_preterm_preterm]


#KOP = np.zeros((3, 69, 64, 2300))
#data_frames = [df_term]

for f, df in enumerate(data_frames):

    for ind in df.index: 

        X = bold_signals[f, ind]

        phases = np.zeros((64, 2300))

        global_kop = np.zeros(2300)

        for i in range(64): 
            phases[i] = Phase_new(X[i], freq)

        Ph[f, ind] = phases

# %% 

# Compute PLV : 

PLV = np.zeros((3,69,64,64))


for group in range(3):
    
    for subject in range(69):
        
        X = Ph[group, subject] 

        for i in range(64): 
            for j in range(64): 
                s = 0 
                for t in range(2300): 
                    s = s + np.e ** (1j * (X[i, t]- X[j,t]))
                s = s / 2300

                PLV[group, subject, i, j] = abs(s)


# %% 

PLV_FT = np.mean(PLV[0], axis=0)

PLV_PT = np.mean(PLV[1], axis=0)

# %%

plt.imshow(PLV_FT)
# %%

plt.imshow(PLV_PT)
# %%

PLV_diff = (PLV_FT - PLV_PT)/PLV_FT

# %% 

fig, ax = plt.subplots()


cax = ax.imshow(PLV_diff, vmin=-0.1, vmax=0.1,  cmap='coolwarm')

cbar = fig.colorbar(cax,
                    ticks=[-0.1, 0, 0.1],
                    format=mticker.FixedFormatter(['< -0.15', '0', '> 0.15']),
                    extend='both'
                    )

ax.set_title("mean PLV (FT - PT)")


# %% 

np.save('plv.npy', PLV)
# %%
