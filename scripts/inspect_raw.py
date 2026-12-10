import pandas as pd

PATH = "data/uniprotkb_taxonomy_id_33208_AND_cc_tiss_2026_12_04.tsv"

df = pd.read_csv(PATH, sep="\t")

print("rows:", len(df))
print()
print("column                        filled")
for col in df.columns:
    n = df[col].notna().sum()
    print(f"{col:28s}  {n:6,}  {100*n/len(df):5.1f}%")