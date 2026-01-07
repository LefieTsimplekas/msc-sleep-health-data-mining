import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori,association_rules
from src.data_preprocessing import load_and_preprocess_sleep_data
df=load_and_preprocess_sleep_data("Sleep_health_and_lifestyle_dataset.csv")
# ======================================
# Discretization of continuous features

#Age
df["Age_group"]=pd.cut(df["Age"],bins=[25,35,45,55,65],labels=["26_35", "36_45", "46_55", "56_65"])

#Sleep Duration
df["SleepDuration_cat"]=pd.cut(df["Sleep Duration"],bins=[0, 6, 7, 8, 24],labels=["Short", "Normal", "Adequate", "Long"])

# Stress Level (very important feature)
df["Stress_cat"] = pd.cut(df["Stress Level"],bins=[0, 3, 6, 10],labels=["Low", "Medium", "High"])

# Quality of Sleep
df["SleepQuality_cat"] = pd.cut(df["Quality of Sleep"],bins=[0, 4, 7, 10],labels=["Poor", "Average", "Good"])

# Heart Rate
df["HR_cat"] = pd.cut(df["Heart Rate"],bins=[0, 60, 70, 80, 200],labels=["Low", "Normal", "Elevated", "High"])

# Physical Activity Level
df["Activity_cat"] = pd.cut(df["Physical Activity Level"],bins=[0, 40, 60, 100],labels=['Sedentary', 'Moderate', 'Active'])

# Steps
df["Steps_cat"] = pd.cut(df["Daily Steps"],bins=[0, 5000, 8000, 20000],labels=["Low", "Medium", "High"])

# Blood Pressure
def bp_stage(row):
    s = row["Systolic"]
    d = row["Diastolic"]
    if pd.isna(s) or pd.isna(d):
        return None
    # απλοποιημένη κλιμάκωση
    if s < 120 and d < 80:
        return "Normal"
    elif s < 140 and d < 90:
        return "Elevated"
    else:
        return "High"
df["BP_stage"] = df.apply(bp_stage, axis=1)

# ======================================
# Selection of features
features=["Gender","Sleep Disorder","BMI Category","Age_group","SleepDuration_cat","Stress_cat","SleepQuality_cat","HR_cat","Activity_cat","Steps_cat","BP_stage"]
df_apriori=df[features].dropna()

# ======================================
# Creation of transactions
transactions=[]
for _,row in df_apriori.iterrows():
    items = [f"{col}={row[col]}" for col in df_apriori.columns]
    transactions.append(items)

# ======================================
# One-hot encoding
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df_ohe = pd.DataFrame(te_ary, columns=te.columns_)   

# ======================================
# Apriori

frequent_itemsets = apriori(df_ohe,min_support=0.06,use_colnames=True,max_len=3)
frequent_itemsets=frequent_itemsets.sort_values("support",ascending=False)
frequent_itemsets.to_csv("frequent_itemsets.csv",index=False)

# ======================================
# Association Rules

rules = association_rules(frequent_itemsets,metric="confidence",min_threshold=0.55)
rules=rules.sort_values(["lift","confidence","support"],ascending=False)
positive_rules = rules[rules["lift"] > 1.1].copy()
negative_rules = rules[rules["lift"] < 0.9].copy()

for df_rules in [positive_rules, negative_rules]:
    df_rules["antecedents"] = df_rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    df_rules["consequents"] = df_rules["consequents"].apply(lambda x: ", ".join(sorted(x)))

positive_rules[["antecedents","consequents","support","confidence","lift"]].to_csv("positive_association_rules.csv",index=False)
negative_rules[["antecedents","consequents","support","confidence","lift"]].to_csv("negative_association_rules.csv",index=False)

positive_rules_out = positive_rules[["antecedents","consequents","support","confidence","lift"]]
negative_rules_out = negative_rules[["antecedents","consequents","support","confidence","lift"]]

positive_sd=positive_rules_out[positive_rules_out["consequents"].str.contains("Sleep Disorder=")]
negative_sd=negative_rules_out[negative_rules_out["consequents"].str.contains("Sleep Disorder=")]

positive_sd[["antecedents","consequents","support","confidence","lift"]].to_csv("positive_association_rules_sleep_disorder.csv",index=False)
negative_sd[["antecedents","consequents","support","confidence","lift"]].to_csv("negative_association_rules_sleep_disorder.csv",index=False)

print("\nTOP POSITIVE ASSOCIATION RULES (lift > 1.1)\n")
print(positive_rules_out.sort_values(["lift", "confidence","support"], ascending=False).head(10).to_string(index=False))

print("\nTOP NEGATIVE ASSOCIATION RULES (lift < 0.9)\n")
print(negative_rules_out.sort_values(["lift", "confidence","support"], ascending=True).head(10).to_string(index=False))

print("\nPOSITIVE ASSOCIATION RULES FOR SLEEP DISORDER\n")
print(positive_sd.sort_values(["lift", "confidence","support"], ascending=False).head(10).to_string(index=False))

print("\nNEGATIVE ASSOCIATION RULES FOR SLEEP DISORDER\n")
print(negative_sd.sort_values(["lift", "confidence","support"], ascending=True).head(10).to_string(index=False))