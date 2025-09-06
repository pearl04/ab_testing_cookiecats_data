import pandas as pd
from data_cleanup import data_cleanup
from scipy.stats import chisquare
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
import numpy as np

data = pd.read_csv('cookie_cats.csv')
print(data.shape)

#run data cleanup
data_cleaned = data_cleanup(data)
print(data_cleaned.shape)

# Define experiment + hypotheses 
# What: T = gate_40, C = gate_30.
# Primary: retention_7 (D7).
# Guardrail: retention_1 (D1).
# H0: p7_T − p7_C = 0; H1: ≠ 0 (two-sided).
# Why: Lock goals to avoid p-hacking.
# Double-check: Write these into your notebook header.


# Sanity check: split & SRM 
# What: Count users by version and test SRM (sample ratio mismatch) via χ² on expected 50/50.
# Why: Bad randomization ⇒ don’t trust results.
# Double-check: p-value > 0.05; and proportions ~50/50.

print(data_cleaned['version'].value_counts()/len(data_cleaned))

observed = data_cleaned['version'].value_counts().values
print(observed)
expected = [len(data_cleaned)/2, len(data_cleaned)/2]
print(expected)
chi2, p_value = chisquare(observed, expected)
print(f"Chi-squared: {chi2}, p-value: {p_value}")
if p_value > 0.05:
    print("No significant difference in group sizes (SRM passed).")
else:
    print("Significant difference in group sizes (SRM failed).")


# EDA: overall & by version
# What: Look at overall means; then by version.
# Why: Get a feel for the data; sanity-check goals.
print(data_cleaned[['retention_1', 'retention_7']].mean())
print(data_cleaned.groupby('version')[['retention_1', 'retention_7']].mean())

# Primary analysis: D7 retention by version
# Step 1: count "successes" = number of users retained on D7, by version
successes_d7 = data_cleaned.groupby('version')['retention_7'].sum().values
nobs_d7 = data_cleaned.groupby('version')['retention_7'].count().values

print("Successes:", successes_d7)
print("Sample sizes:", nobs_d7)

# Step 2: run two-proportion z-test (two-sided)
z_stat_d7, p_value_d7 = proportions_ztest(successes_d7, nobs_d7, alternative='two-sided')

# Step 3: compute confidence intervals for each group proportion
confint_d7_0 = proportion_confint(successes_d7[0], nobs_d7[0], alpha=0.05, method='normal')
confint_d7_1 = proportion_confint(successes_d7[1], nobs_d7[1], alpha=0.05, method='normal')

print(f"Z-stat: {z_stat_d7:.3f}, p-value: {p_value_d7:.4f}")
print(f"Group 1 (gate_30): {successes_d7[0]/nobs_d7[0]:.3%}, 95% CI = {confint_d7_0}")
print(f"Group 2 (gate_40): {successes_d7[1]/nobs_d7[1]:.3%}, 95% CI = {confint_d7_1}")

# Step 4: effect size
diff = (successes_d7[1]/nobs_d7[1]) - (successes_d7[0]/nobs_d7[0])
print(f"Absolute difference (gate_40 - gate_30): {diff:.3%}")

# Primary analysis: D1 retention by version
# Step 1: count "successes" = number of users retained on D1, by version
successes_d1 = data_cleaned.groupby('version')['retention_1'].sum().values
nobs_d1 = data_cleaned.groupby('version')['retention_1'].count().values
print("D1 Successes:", successes_d1)
print("D1 Sample sizes:", nobs_d1)

# Step 2: run two-proportion z-test (two-sided) for D1
z_stat_d1, p_value_d1 = proportions_ztest(successes_d1, nobs_d1, alternative='two-sided')

# Step 3: compute confidence intervals for each group proportion for D1
confint_d1_0 = proportion_confint(successes_d1[0], nobs_d1[0], alpha=0.05, method='normal')
confint_d1_1 = proportion_confint(successes_d1[1], nobs_d1[1], alpha=0.05, method='normal')

print(f"D1 Z-stat: {z_stat_d1:.3f}, p-value: {p_value_d1:.4f}")
print(f"Group 1 (gate_30): {successes_d1[0]/nobs_d1[0]:.3%}, 95% CI = {confint_d1_0}")
print(f"Group 2 (gate_40): {successes_d1[1]/nobs_d1[1]:.3%}, 95% CI = {confint_d1_1}")
# Step 4: effect size for D1
diff_d1 = (successes_d1[1]/nobs_d1[1]) - (successes_d1[0]/nobs_d1[0])
print(f"D1 Absolute difference (gate_40 - gate_30): {diff_d1:.3%}")



# let’s add this robustness check.
# We’ll split players into low vs. high engagement based on their total sum_gamerounds (median split), then re-run the two-proportion z-test for D7 in each slice.

#Find median sum_gamerounds
median_rounds = data_cleaned['sum_gamerounds'].median()
print("Median gamerounds:", median_rounds)

#Create segment lables
data_cleaned['engagement'] = np.where(data_cleaned['sum_gamerounds'] <= median_rounds, 'low', 'high')

#Run z-test within each slice
for group in ['low', 'high']:
    slice_df = data_cleaned[data_cleaned['engagement'] == group]
    
    successes = slice_df.groupby('version')['retention_7'].sum().values
    nobs = slice_df.groupby('version')['retention_7'].count().values
    
    z_stat, p_value = proportions_ztest(successes, nobs, alternative='two-sided')
    diff = (successes[1]/nobs[1]) - (successes[0]/nobs[0])
    
    print(f"\n{group.capitalize()} engagement players:")
    print(f"Retention (gate_30 vs gate_40): {successes[0]/nobs[0]:.3%} vs {successes[1]/nobs[1]:.3%}")
    print(f"Absolute difference: {diff:.3%}")
    print(f"Z-stat: {z_stat:.3f}, p-value: {p_value:.4f}")