#!/usr/bin/env python3
# -*- coding: utf-8 -*-


# %% Import modules: 

from psmpy import PsmPy
from psmpy.functions import cohenD
from psmpy.plotting import *

import pandas as pd

# %% Import data: 

df_term = pd.read_csv("term-subjects.csv", index_col=[0])
df_preterm = pd.read_csv("preterm-subjects.csv", index_col=[0])

# %% Matching data 2 Prepare data 

# Combine 

df_term['isPreterm'] = 0.0
df_preterm['isPreterm'] = 1

df_all = pd.concat([df_term, df_preterm])

df_all = df_all.reset_index()

df_all = df_all[[ 'participant_id', 'session_id','isPreterm', 'scan_age', 'sex',
                 'radiology_score', 'birth_age', 'birth_weight'
                 ]]

#df_all['matrix_ind'] = df_all['matrix_ind'] + df_all['isPreterm'] * 271


df_all.loc[df_all["sex"] == "male", "sex"] = 1.0
df_all.loc[df_all["sex"] == "female", "sex"] = 0.0

df_all['sex'] = df_all['sex'].astype(float)

df_all = df_all[df_all.radiology_score <=4]

#df_all = df_all[df_all.birth_age > 27]

# %% Matching data 3

psm = PsmPy(df_all, treatment='isPreterm', indx='participant_id', exclude = ['birth_age', 'birth_weight', 'session_id'])

psm.logistic_ps(balance = True)
psm.predicted_data

psm.knn_matched(matcher='propensity_logit', replacement=False, caliper=None)

df_all_matched = psm.df_matched

# %% Matching data 4

df = df_all.loc[df_all['participant_id'].isin(df_all_matched['participant_id'].values)]

df_term = df[df.isPreterm == False]
df_preterm = df[df.isPreterm == True]

# %% import preterm birth preterm scan data

df_preterm_preterm = pd.read_csv("preterm-preterm-subjects.csv", index_col=[0])

df_preterm_preterm = df_preterm_preterm[df_preterm_preterm.radiology_score <=4]

df_preterm_preterm = df_preterm_preterm.sample(69)

df_preterm_preterm['isPreterm'] = 2



# %%

df_term.to_csv("matched-term-subjects.csv")
df_preterm.to_csv("matched-preterm-subjects.csv")
df_preterm_preterm.to_csv("matched-preterm-preterm-subjects.csv")
