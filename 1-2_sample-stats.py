#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# %% Import libraries
import pandas as pd
import numpy as np

# %% Load the sample
df_term = pd.read_csv("matched-term-subjects.csv", index_col=[0])
df_preterm = pd.read_csv("matched-preterm-subjects.csv", index_col=[0])
df_preterm_preterm = pd.read_csv("matched-preterm-preterm-subjects.csv", index_col=[0])
# %%

df = df_preterm_preterm
sex = 'female'

# %% 
df[df['sex'] == sex ].birth_age.mean()

# %% 
df[df['sex'] == sex ].birth_age.std()

# %% 
df[df['sex'] == sex ].scan_age.mean()

# %% 
df[df['sex'] == sex ].scan_age.std()

# %% 
df[df['sex'] == sex ].birth_weight.mean()

# %%
df[df['sex'] == sex ].birth_weight.std()


# %%
