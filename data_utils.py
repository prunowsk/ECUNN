import pandas as pd
import numpy as np

def process_real_hondata_log(csv_file_path, simlator):
    #read in data from csv datalog file
    df_raw = pd.read_csv(csv_file_path, sep=None, engine="python")

    df_raw.columns = df_raw.columns.str.strip().str.lower()

    #create an array to store processed data
    processed_rows[]

    for _, frame in df_raw.iterrows():
        rpm = frame['rpm']

        #hondata fuel tables don't have anything below 400rom
        if(rpm<400):
            continue

        map_mbar = frame['map'] * 1000.0 if frame['map'] < 2.0 else frame['map']