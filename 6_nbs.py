# %% 

import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd 

from scipy.io import loadmat
import matplotlib.ticker as mticker
import networkx as nx

from scipy.stats import ttest_ind
from scipy.stats import f_oneway

from bct import nbs_bct

# %%

# Load PLV matrices 

PLV = np.load('plv.npy')

# %% 

PLV_FT_n = np.zeros((64,64,69))

for subject in range(69): 
    PLV_FT_n[:, :, subject] = PLV[0, subject]

PLV_PT_n = np.zeros((64,64,69))

for subject in range(69): 
    PLV_PT_n[:, :, subject] = PLV[1, subject]


# %%

pval, adj, null = nbs_bct(PLV_FT_n, PLV_PT_n, 3.1, tail='right', paired=True)
# %%
pval
# %% 

np.unique(adj)

# %%
adj
# %%

adj[adj==4].shape
# %%

connections = np.where(adj == 4)


# %%

GG = 0 
GS = 0
SS = 0  

for i in range(152): 
    if connections[0][i] < 32: 
        if connections[1][i] < 32: 
            GG = GG + 1 
        else: 
            GS = GS + 1 
    else: 
        if connections[1][i] < 32: 
            GS =  GS +  1
        else: 
            SS = SS + 1 
# %%

GG

GS
# %%

SS

# %% 

A = np.zeros((64, 64))

A[adj ==4] = 1
# %%

plt.imshow(A)

# %% 

G = nx.from_numpy_array(A)
# %%

sub_G = G.subgraph(list(nx.connected_components(G))[4])
# %%

nx.draw(G)
# %%

color_map = []
for node in sub_G:
    if node < 32:
        color_map.append('red')
    else: 
        color_map.append('blue')      

edges_color_map = []

for edge in sub_G.edges: 
    if edge[0] < 32:
        if edge[1] < 32: 
            edges_color_map.append('red')
        else: 
            edges_color_map.append('orange')
    else: 
        if edge[1] < 32: 
            edges_color_map.append('orange')
        else: 
            edges_color_map.append('blue')

nx.draw_circular(sub_G, node_color=color_map, edge_color=edges_color_map, with_labels=True)

#nx.draw(sub_G)

# %%
