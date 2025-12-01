import polaris as po
# import polars as pl
import pandas as pd


# load dtataset
dataset = po.load_dataset("asap-discovery/antiviral-admet-2025-unblinded")

# dataset.size()  # result: (560, 8)

# convert into a workable format (list -> dataframe)
rows = dataset.rows
cols = dataset.columns

data = []
for row in rows:
    row_data = {col: dataset[row, col] for col in cols}
    data.append(row_data)

# convert to dataframe
df = pd.DataFrame(data)
# save to .csv file to further dataprep 
df.to_csv('polaris.csv')

