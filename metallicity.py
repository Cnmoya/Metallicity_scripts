import numpy as np
import pandas as pd
test = pd.read_csv("results_s23_g235_v11/spec1d_s000000023_g235_linefits.csv")


OIII = OIII_5007+OIII_4959 
OIII_ratio = OIII_4363/H_gamma*(H_beta/OIII)*(1/2.1)
ne = 300

logOH = np.log10(OIII/H_Beta)
def t_OIII(OIII_ratio):
    t = 0.7840-0.0001357*OIII_ratio +48.44/OIII_ratio