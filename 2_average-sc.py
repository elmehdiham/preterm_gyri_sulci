#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#%% 
import pandas as pd
from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from scipy.stats import ttest_ind
from sklearn.linear_model import LinearRegression
from scipy import stats
import seaborn as sns


# %% 
from Utilities import StatisticalSignificance as stsg

# %%

df_term = pd.read_csv("matched-term-subjects.csv", index_col=[0])
df_preterm = pd.read_csv("matched-preterm-subjects.csv", index_col=[0])
df_preterm_preterm = pd.read_csv("matched-preterm-preterm-subjects.csv", index_col=[0])

# %%

df_term.reset_index(drop=True, inplace=True)
df_preterm.reset_index(drop=True, inplace=True)
df_preterm_preterm.reset_index(drop=True, inplace=True)

# %% 

df_preterm_preterm['isPreterm'] = 2

#%% 

SCs_term = np.zeros((69, 64, 64))
SCs_preterm = np.zeros((69, 64, 64))
SCs_preterm_preterm = np.zeros((69, 64, 64))


for ind in df_term.index: 
    subject = df_term.loc[ind, 'participant_id']
    session = df_term.loc[ind, 'session_id']
    filename = "data/sc_normalized/term_birth_term_scan/sub-{}_ses-{}_sc.mat".format(subject, session)
    SCs_term[ind] = loadmat(filename)['sc']


# Preterm
for ind in df_preterm.index: 
    subject = df_preterm.loc[ind, 'participant_id']
    session = df_preterm.loc[ind, 'session_id']
    filename = "data/sc_normalized/preterm_birth_term_scan/sub-{}_ses-{}_sc.mat".format(subject, session)
    SCs_preterm[ind] = loadmat(filename)['sc']

# Preterm preterm
for ind in df_preterm_preterm.index: 
    subject = df_preterm_preterm.loc[ind, 'participant_id']
    session = df_preterm_preterm.loc[ind, 'session_id']
    filename = "data/sc_normalized/preterm_birth_preterm_scan/sub-{}_ses-{}_sc.mat".format(subject, session)
    SCs_preterm_preterm[ind] = loadmat(filename)['sc']


# %% Compute GG_weights, GS_wieght and SS weights and add them to the dataframe

# -----------------------------------------------------------------------------
# Term subjects 
# -----------------------------------------------------------------------------

df_term["gg_weights"] = " "
df_term["gs_weights"] = " "
df_term["ss_weights"] = " "


# Term subjects:

for i in range(69):

    XX = np.triu(SCs_term[i])
    df_term.loc[i, 'gg_weights']  = XX[:32, :32].sum()/496
    df_term.loc[i, 'gs_weights'] = XX[:32, 32:].sum()/1024
    df_term.loc[i, 'ss_weights'] = XX[32:, 32:].sum()/496    


# %% Compute GG_weights, GS_wieght and SS weights for Preterm subjects
# -----------------------------------------------------------------------------
# Preterm subjects 
# -----------------------------------------------------------------------------

df_preterm["gg_weights"] = " "
df_preterm["gs_weights"] = " "
df_preterm["ss_weights"] = " "



for i in range(69):

    XX = np.triu(SCs_preterm[i])
    df_preterm.loc[i, 'gg_weights']  = XX[:32, :32].sum()/496
    df_preterm.loc[i, 'gs_weights'] = XX[:32, 32:].sum()/1024
    df_preterm.loc[i, 'ss_weights'] = XX[32:, 32:].sum()/496  

# %% 

# %% Compute GG_weights, GS_wieght and SS weights for Preterm preterm subjects

# -----------------------------------------------------------------------------
# Preterm subjects 
# -----------------------------------------------------------------------------

df_preterm_preterm["gg_weights"] = " "
df_preterm_preterm["gs_weights"] = " "
df_preterm_preterm["ss_weights"] = " "

for i in range(69):

    XX = np.triu(SCs_preterm_preterm[i])
    df_preterm_preterm.loc[i, 'gg_weights']  = XX[:32, :32].sum()/496
    df_preterm_preterm.loc[i, 'gs_weights'] = XX[:32, 32:].sum()/1024
    df_preterm_preterm.loc[i, 'ss_weights'] = XX[32:, 32:].sum()/496  

# %% 

# Compute the Coeff GG/GS

df_term['coeff'] = (df_term['gg_weights'] / df_term['gs_weights']).astype(float)
df_preterm['coeff'] = (df_preterm['gg_weights'] / df_preterm['gs_weights']).astype(float)
df_preterm_preterm['coeff'] = (df_preterm_preterm['gg_weights'] / df_preterm_preterm['gs_weights']).astype(float)


# %% 

# Merge the three dataframes into one : 

df = pd.concat([df_term, df_preterm, df_preterm_preterm])
df = df.reset_index(drop = True)

# %% 

df_term.to_csv("2_term_coeff.csv")
df_preterm.to_csv("2_preterm_coeff.csv")
df_preterm_preterm.to_csv("2_preterm_preterm_coeff.csv")


# %% Trying to plot directly with matplotlib

fig, ax = plt.subplots(1, figsize = (4,5))

A = df[df['isPreterm'] == 0].coeff
B = df[df['isPreterm'] == 1].coeff
C = df[df['isPreterm'] == 2].coeff

data = np.stack((A, B, C), axis=1)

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
ax.set_ylabel(r'$\dfrac{<SC_{GG}>}{<SC_{GS}>}$',fontsize = fontsize, labelpad = 6, **csfont)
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

# %% Three plots

fig, ax = plt.subplots(1, 3, figsize= (12,5))

fig.tight_layout(pad=2)


A = df[df['isPreterm'] == 0].gg_weights.astype(float)
B = df[df['isPreterm'] == 1].gg_weights.astype(float)
C = df[df['isPreterm'] == 2].gg_weights.astype(float)

A2 = df[df['isPreterm'] == 0].gs_weights.astype(float)
B2 = df[df['isPreterm'] == 1].gs_weights.astype(float)
C2 = df[df['isPreterm'] == 2].gs_weights.astype(float)

A3 = df[df['isPreterm'] == 0].ss_weights.astype(float)
B3 = df[df['isPreterm'] == 1].ss_weights.astype(float)
C3 = df[df['isPreterm'] == 2].ss_weights.astype(float)

data = np.stack((A, B, C), axis=1)
data2 = np.stack((A2, B2, C2), axis=1)
data3 = np.stack((A3, B3, C3), axis=1)


# Boxplot parameters: 
widths=0.5
labels = ['FT', 'PT', 'PP']
boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)

bp = ax[0].boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
                 showcaps=False, showfliers=False, boxprops=boxprops)

bp2 = ax[1].boxplot(x=data2, widths=widths, patch_artist=True, labels=labels,
                 showcaps=False, showfliers=False, boxprops=boxprops)

bp3 = ax[2].boxplot(x=data3, widths=widths, patch_artist=True, labels=labels,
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

for i in range(3): 

    bp2['whiskers'][2*i].set_color(colors[i])
    bp2['whiskers'][2*i+1].set_color(colors[i])
#    ax['caps'][2*i].set_color(colors[i])
#    ax['caps'][2*i+1].set_color(colors[i])
    bp2['boxes'][i].set_color(colors[i])
    bp2['boxes'][i].set_facecolor(colors[i])
    bp2['medians'][i].set_color(colors[i])

for i in range(3): 

    bp3['whiskers'][2*i].set_color(colors[i])
    bp3['whiskers'][2*i+1].set_color(colors[i])
#    ax['caps'][2*i].set_color(colors[i])
#    ax['caps'][2*i+1].set_color(colors[i])
    bp3['boxes'][i].set_color(colors[i])
    bp3['boxes'][i].set_facecolor(colors[i])
    bp3['medians'][i].set_color(colors[i])

# Strip plot: 

sns.stripplot(y=data[:,0], x=1, legend=False, native_scale=True, color='b', ax=ax[0])
sns.stripplot(y=data[:,1], x=2, legend=False, native_scale=True, color='r', ax=ax[0])
sns.stripplot(y=data[:,2], x=3, legend=False, native_scale=True, color='orange', ax=ax[0])

# Strip plot: 

sns.stripplot(y=data2[:,0], x=1, legend=False, native_scale=True, color='b', ax=ax[1])
sns.stripplot(y=data2[:,1], x=2, legend=False, native_scale=True, color='r', ax=ax[1])
sns.stripplot(y=data2[:,2], x=3, legend=False, native_scale=True, color='orange', ax=ax[1])

# Strip plot: 

sns.stripplot(y=data3[:,0], x=1, legend=False, native_scale=True, color='b', ax=ax[2])
sns.stripplot(y=data3[:,1], x=2, legend=False, native_scale=True, color='r', ax=ax[2])
sns.stripplot(y=data3[:,2], x=3, legend=False, native_scale=True, color='orange', ax=ax[2])


for i in range(3):

    ax[i].spines['top'].set_visible(False)
    ax[i].spines['right'].set_visible(False)

# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
#ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
ylabels = ['$<SC_{GG}>$', '$<SC_{GS}>$', '$<SC_{SS}>$']


for i in range(3):


    ax[i].set_ylabel(ylabels[i], fontsize = fontsize, labelpad = 10, **csfont)
    yticks = ax[i].get_yticks()
    yticks = np.round(yticks * 10000, decimals=1)
    
    ax[i].set_yticklabels(labels =yticks, fontsize= 10, **csfont)
    ax[i].set_xticklabels(labels = labels, fontsize= 10, **csfont)



# Statistical Significance 
# First subplot :
X = data

x1, x2 = 1, 3

p_value = ttest_ind(data[:, 0], data[:, 2], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[0], pos=1)

x1, x2 = 1, 1.95
p_value = ttest_ind(data[:, 0], data[:, 1], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[0], pos=0)

x1, x2 = 2.05, 3
p_value = ttest_ind(data[:, 1], data[:, 2], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[0], pos=0)


# Second subplot :
X = data2

x1, x2 = 1, 3

p_value = ttest_ind(data2[:, 0], data[:, 2], alternative='less')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[1], pos=1)

x1, x2 = 1, 1.95
p_value = ttest_ind(data2[:, 0], data[:, 1], alternative='less')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[1], pos=0)

x1, x2 = 2.05, 3
p_value = ttest_ind(data2[:, 1], data[:, 2], alternative='less')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[1], pos=0)



# Third subplot :
X = data3

x1, x2 = 1, 3
p_value = ttest_ind(data3[:, 0], data3[:, 2], alternative='less')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[2], pos=1)


x1, x2 = 1, 1.95
p_value = ttest_ind(data3[:, 0], data3[:, 1], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[2], pos=0)

x1, x2 = 2.05, 3
p_value = ttest_ind(data3[:, 1], data3[:, 2], alternative='greater')[1]
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[2], pos=0)



# Scientific notation 
ylim = ax[0].get_ylim()[1] * 1.02
ax[0].text(0.3,ylim,"$\\times10^4$")

ylim = ax[1].get_ylim()[1] * 1.02
ax[1].text(0.3,ylim,"$\\times10^4$")

ylim = ax[2].get_ylim()[1] * 1.02
ax[2].text(0.3,ylim,"$\\times10^4$")


fig.show()

# %% regression birth age 

# Prepare data 
df = df [df['isPreterm'] != 2]     

X = df['birth_age'].values.reshape(-1, 1)
Y = df['coeff'].values.reshape(-1, 1)

X_term = df_term['birth_age'].values.reshape(-1, 1)
Y_term = df_term['coeff'].values.reshape(-1, 1)

X_preterm = df_preterm['birth_age'].values.reshape(-1, 1)
Y_preterm = df_preterm['coeff'].values.reshape(-1, 1)

# Regression: 
    
linear_regressor = LinearRegression()
linear_regressor.fit(X, Y) 
Y_pred = linear_regressor.predict(X)  
print(linear_regressor.coef_)


# Linear regression outputs: 
slope, intercept, r_value, p_value, std_err = stats.linregress(X[:,0], Y[:,0]) 

print("slope: ", slope)
print("r_value: ", r_value)
print("p_value: ", p_value)

slope = "%.2f" % round(slope,2)
r_value = "%.2f" % round(r_value,2)
p_value = "%.4f" % round(p_value,4)

# Create a figure : 
fig = plt.figure(2)
ax = fig.add_subplot()

# Add title and labels :
ax.set_xlabel('Birth Age', fontsize = 20, labelpad = 20)
ax.set_ylabel('Gyr-Gyr weights / Gyr-Sul weights ', fontsize = 20, labelpad = 15)


# add text to the plot: 
ax.text(27, 2.9, 'slope = '+slope+' \n''r_value = '+r_value+'\np_value = '+p_value,
        style = 'oblique', bbox ={'facecolor':'white', 'alpha':0.5, 'pad': 10},
        fontsize = 16)

ax.scatter(X_term, Y_term, color='cornflowerblue')
ax.scatter(X_preterm, Y_preterm, color='darkorange')
ax.plot(X, Y_pred, color='black')
ax.legend(labels=['FT','PT'])

plt.show()

# %% regression birth weight 

# Prepare data: 
df = df [df['isPreterm'] != 2]     
X = df['birth_weight'].values.reshape(-1, 1)
Y = df['coeff'].values.reshape(-1, 1)

X_term = df_term['birth_weight'].values.reshape(-1, 1)
Y_term = df_term['coeff'].values.reshape(-1, 1)

X_preterm = df_preterm['birth_weight'].values.reshape(-1, 1)
Y_preterm = df_preterm['coeff'].values.reshape(-1, 1)

# Regression

linear_regressor = LinearRegression()
linear_regressor.fit(X, Y) 
Y_pred = linear_regressor.predict(X)  
print(linear_regressor.coef_)


# Linear regression outputs: 
slope, intercept, r_value, p_value, std_err = stats.linregress(X[:,0], Y[:,0]) 

print("slope: ", slope)
print("r_value: ", r_value)
print("p_value: ", p_value)

slope = "%.2f" % round(slope,2)
r_value = "%.2f" % round(r_value,2)
p_value = "%.4f" % round(p_value,4)

# Create a figure : 
fig = plt.figure(figsize=(5,4))
ax = fig.add_subplot()

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
ax.set_xlabel('Birth Weight (kg)', fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel('G-G weights / G-S weights ', fontsize = fontsize, labelpad = 10, **csfont)


# add text to the plot: 
#ax.text(1.1, 2.9, 'slope = '+slope+' \n''r_value = '+r_value+'\np_value = '+p_value,
#        style = 'oblique', bbox ={'facecolor':'white', 'alpha':0.5, 'pad': 10},
#        fontsize = 16)

ax.text(0.41, 0.1, '$\\beta$ = '+slope +'*', bbox ={'facecolor':'white', 'alpha':0.5, 'pad': 10},
        fontsize = 16)

ax.scatter(X_term, Y_term, color='b')
ax.scatter(X_preterm, Y_preterm, color='r')
ax.plot(X, Y_pred, color='black')
ax.legend(labels=['FT','PT'])

# Add title and labels :
#ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel(' G-G weights / G-S weights ', fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel('Birth Weight (kg)', fontsize = fontsize, labelpad = 10, **csfont)

labels = ax.get_xticks()

ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)
ax.set_yticklabels(labels = [-0.5,0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], fontsize= 10, **csfont)


#plt.xlabel('xlabel',**csfont)

plt.show()


# %% 
# ######################################
# New mixing plots 
# ######################################

#---------------------
#regression birth age 
#---------------------

# Prepare data 
df = df [df['isPreterm'] != 2]     

X1 = df['birth_age'].values.reshape(-1, 1)
Y1 = df['coeff'].values.reshape(-1, 1)

X_term1 = df_term['birth_age'].values.reshape(-1, 1)
Y_term1 = df_term['coeff'].values.reshape(-1, 1)

X_preterm1 = df_preterm['birth_age'].values.reshape(-1, 1)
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
# regression birth weight 
#-------------------------

# Prepare data: 
df = df [df['isPreterm'] != 2]     
X2 = df['birth_weight'].values.reshape(-1, 1)
Y2 = df['coeff'].values.reshape(-1, 1)

X_term2 = df_term['birth_weight'].values.reshape(-1, 1)
Y_term2 = df_term['coeff'].values.reshape(-1, 1)

X_preterm2 = df_preterm['birth_weight'].values.reshape(-1, 1)
Y_preterm2 = df_preterm['coeff'].values.reshape(-1, 1)

# Regression

linear_regressor = LinearRegression()
linear_regressor.fit(X2, Y2) 
Y_pred2 = linear_regressor.predict(X2)  
print(linear_regressor.coef_)


# Linear regression outputs: 
slope, intercept, r_value, p_value, std_err = stats.linregress(X2[:,0], Y2[:,0]) 

slope2 = "%.2f" % round(slope,2)
r_value2 = "%.2f" % round(r_value,2)
p_value2 = "%.4f" % round(p_value,4)


#-------------------------
# Plotting: 
#-------------------------

# Create a figure : 
fig, ax = plt.subplots(1,2, figsize=(7.5,4))

fig.tight_layout(pad=0.1)


csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
ax[0].set_ylabel(r'$\dfrac{<SC_{GG}>}{<SC_{GS}>}$',fontsize = fontsize, labelpad = 6, **csfont)

ax[0].set_xlabel('Gestational age (weeks)', fontsize = fontsize, labelpad = 10, **csfont)
ax[1].set_xlabel('Birth Weight (kg)', fontsize = fontsize, labelpad = 10, **csfont)

# First subplot 
ax[0].scatter(X_term1, Y_term1, color='b')
ax[0].scatter(X_preterm1, Y_preterm1, color='r')
ax[0].plot(X1, Y_pred1, color='black')
ax[0].legend(labels=['FT','PT'])

# Second subplot 
ax[1].scatter(X_term2, Y_term2, color='b')
ax[1].scatter(X_preterm2, Y_preterm2, color='r')
ax[1].plot(X2, Y_pred2, color='black')
ax[1].legend(labels=['FT','PT'])

# Add slope information
ax[0].text(36.49, 0.07, '$\\beta$ = '+slope1 +'*', bbox ={'facecolor':'white', 'alpha':1, 'pad': 5},
   
        fontsize = 16)
ax[1].text(3.13, 0.07, '$\\beta$ = '+slope2 +'*', bbox ={'facecolor':'white', 'alpha':1, 'pad': 5},
        fontsize = 16)

# Ticks: 

labels = ax[0].get_xticks()
ax[0].set_xticklabels(labels = labels, fontsize= 10, **csfont)

labels = ax[1].get_xticks()
ax[1].set_xticklabels(labels = labels, fontsize= 10, **csfont)

ax[0].set_yticklabels(labels = [-0.5,0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], fontsize= 10, **csfont)

for i in range(2):

    ax[i].spines['top'].set_visible(False)
    ax[i].spines['right'].set_visible(False)