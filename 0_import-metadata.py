#!/usr/bin/env python3
# -*- coding: utf-8 -*-


# %% Import modules

import numpy as np
import pandas as pd
from scipy.io import loadmat
import os
import re 

# %% 

# Import metadata and construct a dataframe suitable for your analysis: 

metadata = pd.read_csv('metadata-combined.tsv', sep='\t')

#
# %% 

# ---------------------
# Full-term Subjects : 
# ---------------------

df_term = metadata[['participant_id', 'session_id','birth_age','birth_weight',
                    'scan_age', 'radiology_score', 'sex']]


# Add matrix index in the dataframe subject

matrix_index = len(df_term) * ['na']
df_term["matrix_ind"] = matrix_index

current_directory = os.getcwd()

directory = current_directory + "/data/sc_new/term_birth_term_scan"

# Import subject SC matrices 

SCs_term = np.zeros((271, 64, 64))

s = 0

for filename in os.listdir(directory):
    SCs_term[s] = loadmat(directory+'/'+filename)['sc']
    
    subject = re.search('sub-(.+?)_ses', filename).group(1)
    session = int(re.search('ses-(.+?)_sc', filename).group(1))
    
    
    a = df_term.loc[(df_term["participant_id"] == subject) &
                    (df_term["session_id"] == session)]

    df_term.loc[a.index[0], "matrix_ind"] = s
    s = s + 1


# Remove unused data 
df_term = df_term[df_term["matrix_ind"] != 'na']


# Index the dataframe by matrix indices and sort accordignly

df_term.set_index('matrix_ind', inplace = True)

df_term.sort_values(by='matrix_ind', inplace = True)


# %% 

# -------------------
# Pre-term Subjects :
# -------------------


df_preterm = metadata[['participant_id', 'session_id',
                       'birth_age', 'birth_weight', 'scan_age', 'radiology_score', 'sex']]

# Add matrix index in the dataframe subject

matrix_index = len(df_preterm) * ['na']

df_preterm["matrix_ind"] = matrix_index

# Import subject SC matrices 

directory = current_directory + "/data/sc_new/preterm_birth_term_scan"

SCs_preterm = np.zeros((80, 64, 64))
s = 0

for filename in os.listdir(directory):

    SCs_preterm[s] = loadmat(directory+'/'+filename)['sc']

    subject = re.search('sub-(.+?)_ses', filename).group(1)
    session = int(re.search('ses-(.+?)_sc', filename).group(1))

    a = df_preterm.loc[(df_preterm["participant_id"] == subject) &
                       (df_preterm["session_id"] == session)]

    df_preterm.loc[a.index[0], "matrix_ind"] = s

    s = s + 1

# Remove unused data 
df_preterm = df_preterm[df_preterm["matrix_ind"] != 'na']

    
# Index the dataframe by matrix indices and sort accordignly

df_preterm.set_index('matrix_ind', inplace = True)
df_preterm.sort_values(by='matrix_ind', inplace = True) 


# %% 

# --------------------------------
# Preterm, preterm scan subjects :
# --------------------------------

df_preterm_preterm = metadata[['participant_id', 'session_id',
                       'birth_age', 'birth_weight', 'scan_age', 'radiology_score', 'sex']]

# Add matrix index in the dataframe subject

matrix_index = len(df_preterm_preterm) * ['na']

df_preterm_preterm["matrix_ind"] = matrix_index

# Import subject SC matrices 

SCs_preterm_preterm = np.zeros((86, 64, 64))

directory = current_directory + "/data/sc_new/preterm_birth_preterm_scan"

s = 0

for filename in os.listdir(directory):

    SCs_preterm_preterm[s] = loadmat(directory+ '/'+ filename)['sc']

    subject = re.search('sub-(.+?)_ses', filename).group(1)
    session = int(re.search('ses-(.+?)_sc', filename).group(1))

    a = df_preterm_preterm.loc[(df_preterm_preterm["participant_id"] == subject) &
                       (df_preterm_preterm["session_id"] == session)]

    df_preterm_preterm.loc[a.index[0], "matrix_ind"] = s

    s = s + 1

# Remove unused data 
df_preterm_preterm = df_preterm_preterm[df_preterm_preterm["matrix_ind"] != 'na']

    
# Index the dataframe by matrix indices and sort accordignly

df_preterm_preterm.set_index('matrix_ind', inplace = True)
df_preterm_preterm.sort_values(by='matrix_ind', inplace = True) 

# %% 

# Save dataframes into a CSV files to be used later 

df_term.to_csv("term-subjects.csv")
df_preterm.to_csv("preterm-subjects.csv")
df_preterm_preterm.to_csv("preterm-preterm-subjects.csv")
