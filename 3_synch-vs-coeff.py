#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# %% Import packages 

import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy import signal
from scipy.io import loadmat
from scipy.stats import ttest_ind
from scipy import stats
from sklearn.linear_model import LinearRegression
import seaborn as sns

# %% 
from Utilities.synchfunc import Phase_new, phase_coherence
from Utilities import StatisticalSignificance as stsg

# %% Import data 

df_term = pd.read_csv("2_term_coeff.csv", index_col=[0])
df_preterm = pd.read_csv("2_preterm_coeff.csv", index_col=[0])
df_preterm_preterm = pd.read_csv("2_preterm_preterm_coeff.csv", index_col=[0])

# %%

df_term["mean_synch"] = 0
df_preterm["mean_synch"] = 0
df_preterm_preterm["mean_synch"] = 0

# %%

bold_signals = np.zeros((3, 69, 64, 2300))

# %% Load BOLD signals

data_frames = [df_term,df_preterm,df_preterm_preterm]

for i, df in enumerate(data_frames):

    for ind in df_term.index: 
        
        subject = df.loc[ind, 'participant_id']
        session = df.loc[ind, 'session_id']
        filename = "data/mean_signals2/sub-{}_ses-{}_mean_signal.mat".format(subject, session)

        bold_signals[i,ind] = loadmat(filename)['mean_signal']

# %% Compute Mean Synchronization

freq = [0.02, 0.1]
for f, df in enumerate(data_frames):

    for ind in df.index: 

        X = bold_signals[f, ind]

        phases = np.zeros((64, 2300))

        global_kop = np.zeros(2300)
        gyri_kop = np.zeros(2300)
        sulci_kop = np.zeros(2300)

        for i in range(64): 
            phases[i] = Phase_new(X[i], freq)

        for i in range(2300): 
            global_kop[i] = phase_coherence(phases[:, i])

        df.loc[ind,"mean_synch"] = global_kop.mean()

# %% 

# %% 

# Plot Mean Synchronization (FT vs PT vs PP)

data = np.zeros((69, 3))

data[:,0] = df_term["mean_synch"]
data[:,1] = df_preterm["mean_synch"]
data[:,2] = df_preterm_preterm["mean_synch"]


fig, ax = plt.subplots(1, figsize = (4,5))



# Boxplot parameters: 
widths=0.5
labels = ['FT', 'PT', 'PP']
boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)

bp = ax.boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
                 showcaps=False, showfliers=False, boxprops=boxprops)

colors = ['b', 'r', 'orange']

for i in range(3): 

    bp['whiskers'][2*i].set_color(colors[i])
    bp['whiskers'][2*i+1].set_color(colors[i])
#    ax['caps'][2*i].set_color(colors[i])
#    ax['caps'][2*i+1].set_color(colors[i])
    bp['boxes'][i].set_color(colors[i])
    bp['boxes'][i].set_facecolor(colors[i])
    bp['medians'][i].set_color(colors[i])

# Strip plot: 

sns.stripplot(y=data[:,0], x=1, legend=False, native_scale=True, color='b', alpha=0.7)
sns.stripplot(y=data[:,1], x=2, legend=False, native_scale=True, color='r')
sns.stripplot(y=data[:,2], x=3, legend=False, native_scale=True, color='orange')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
#ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel('Mean Synchronization',fontsize = fontsize, labelpad = 6, **csfont)
ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)
ax.set_yticklabels(labels = [-0.5,0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], fontsize= 10, **csfont)

# Statistical Significance 
X = data

x1, x2 = 1, 3

p_value = ttest_ind(data[:, 0], data[:, 2], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax, pos=1)

x1, x2 = 1, 1.95
p_value = ttest_ind(data[:, 0], data[:, 1], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax, pos=0)

x1, x2 = 2.05, 3
p_value = ttest_ind(data[:, 1], data[:, 2], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax, pos=0)

fig.show()

# %%

# %% 

# ######################################
# Regression Coeff vs synchronization
# ######################################

# Prepare data 

df = pd.concat([df_term, df_preterm])
df = df.reset_index(drop = True)


X1 = df['mean_synch'].values.reshape(-1, 1)
Y1 = df['coeff'].values.reshape(-1, 1)

X_term1 = df_term['mean_synch'].values.reshape(-1, 1)
Y_term1 = df_term['coeff'].values.reshape(-1, 1)

X_preterm1 = df_preterm['mean_synch'].values.reshape(-1, 1)
Y_preterm1 = df_preterm['coeff'].values.reshape(-1, 1)

# Regression: 
    
linear_regressor = LinearRegression()
linear_regressor.fit(X1, Y1) 
Y_pred1 = linear_regressor.predict(X1)  
print(linear_regressor.coef_)


# Linear regression outputs: 
slope, intercept, r_value, p_value, std_err = stats.linregress(X1[:,0], Y1[:,0]) 

#print("slope: ", slope)
#print("r_value: ", r_value)
#print("p_value: ", p_value)

slope1 = "%.2f" % round(slope,2)
r_value1 = "%.2f" % round(r_value,2)
p_value1 = "%.4f" % round(p_value,4)

#-------------------------
# Plotting: 
#-------------------------

# Create a figure : 
fig, ax = plt.subplots(1, figsize=(5,4))

#fig.tight_layout(pad=0.1)


csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
#ax.set_ylabel('G-G weights / G-S weights ', fontsize = fontsize, labelpad = 10, **csfont)

ax.set_ylabel(r'$\dfrac{<SC_{GG}>}{<SC_{GS}>}$',fontsize = fontsize, labelpad = 6, **csfont)

ax.set_xlabel('Global Mean Synchronization', fontsize = fontsize, labelpad = 10, **csfont)

# First subplot 
ax.scatter(X_term1, Y_term1, color='b')
ax.scatter(X_preterm1, Y_preterm1, color='r')
ax.plot(X1, Y_pred1, color='black')
ax.legend(labels=['FT','PT'])

# Ticks: 
labels = ax.get_xticks()
labels = np.round(labels, decimals=2)
ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)

ylabels = ax.get_yticks()

ax.set_yticklabels(labels = ylabels, fontsize= 10, **csfont)


ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Slope information 
ax.text(0.66, 0.07, '$\\beta$ = '+slope1 +'*', bbox ={'facecolor':'white', 'alpha':1, 'pad': 5}, 
        fontsize = 16)
