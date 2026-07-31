import pandas as pd
df = pd.read_csv("training_part/kg_reverse_edges.csv")
print(df["display_relation"].value_counts())
print(f"\nTotal reverse rows: {len(df)}")
