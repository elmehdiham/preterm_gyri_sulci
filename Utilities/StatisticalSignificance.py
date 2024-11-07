#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns
from Utilities import StatisticalSignificance as stsg
import numpy as np

def plot_boxplot(data, labels, ylabels): 

    ## -----------
    ## Plotting : 
    ## -----------

    fig, ax = plt.subplots(1, 1, figsize= (4,5))
    widths=0.5
    boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)

    bp = ax.boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
                    showcaps=False, showfliers=False, boxprops=boxprops)

    colors=['blue', 'red', 'orange']

    for i in range(3): 

        bp['whiskers'][2*i].set_color(colors[i])
        bp['whiskers'][2*i+1].set_color(colors[i])
    #    ax['caps'][2*i].set_color(colors[i])
    #    ax['caps'][2*i+1].set_color(colors[i])
        bp['boxes'][i].set_color(colors[i])
        bp['boxes'][i].set_facecolor(colors[i])
        bp['medians'][i].set_color(colors[i])


    sns.stripplot(y=data[:,0], x=1, legend=False, native_scale=True, color=colors[0], ax=ax)
    sns.stripplot(y=data[:,1], x=2, legend=False, native_scale=True, color=colors[1], ax=ax)
    sns.stripplot(y=data[:,2], x=3, legend=False, native_scale=True, color=colors[2], ax=ax)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ylabels and xlabel 

    csfont = {'fontname':'serif'}

    fontsize = 13

    # Add title and labels :
    #ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
    ylabels = ylabels

    ax.set_ylabel(ylabels, fontsize = fontsize, labelpad = 10, **csfont)
    yticks = ax.get_yticks()
    yticks = np.round(yticks, decimals=2)
    ax.set_yticklabels(labels =yticks, fontsize= 10, **csfont)
    ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)

    # Statistical Significance 
    # First subplot :
    X = data

    x1, x2 = 1, 3

    p_value = ttest_ind(data[:, 0], data[:, 2], alternative="greater")[1]
    if p_value > 0.95:
            p_value = ttest_ind(data[:, 0], data[:, 2], alternative="less")[1]
    
    text = stsg.stat_significance_text(p_value)
    stsg.stat_significance_plot(X, x1, x2, text, ax, pos=1)

    #
    x1, x2 = 1, 1.95
    p_value = ttest_ind(data[:, 0], data[:, 1], alternative="greater")[1]
    if p_value > 0.95:
        p_value = ttest_ind(data[:, 0], data[:, 1], alternative="less")[1]
    text = stsg.stat_significance_text(p_value)
    stsg.stat_significance_plot(X, x1, x2, text, ax, pos=0)

    x1, x2 = 2.05, 3
    p_value = ttest_ind(data[:, 1], data[:, 2], alternative="greater")[1]
    if p_value > 0.95:
        p_value = ttest_ind(data[:, 1], data[:, 2], alternative="less")[1]
    
    text = stsg.stat_significance_text(p_value)
    stsg.stat_significance_plot(X, x1, x2, text, ax, pos=0)
    
    return fig, ax


def stat_significance_plot(X, x1, x2, text, ax, pos):
    
    dis = (ax.get_ylim()[1] - ax.get_ylim()[0])/8.5

    if pos :
        y, h, col = X.max() + dis*2, dis/5, 'k'
    else: 
        y, h, col = X.max() + dis, dis/5, 'k'

    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1, c=col)
    ax.text((x1+x2)*.5, y+h, text, ha='center', va='bottom', color=col)


def stat_significance_text(p_value): 

    if p_value > 0.95: 
        p_value_text = "Reverse direction"
    elif p_value > 0.05: 
        p_value_text = "ns"
    elif p_value > 0.01:
        p_value_text = "P < 0.05"
    elif p_value > 0.001:
        p_value_text = "P < 0.01"  
    elif p_value > 0.0001:
        p_value_text = "P < 0.001"  
    else: 
        p_value_text = "P < 0.0001"  

        
    return p_value_text
