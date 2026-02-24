import numpy as np
import scipy.stats as stats

# -------------------------------------------------
# Simulated Dataset
# -------------------------------------------------

np.random.seed(42)

# Continuous variables
age = np.random.normal(50, 10, 100)
bmi = np.random.normal(27, 4, 100)
weight = np.random.normal(70, 12, 100)

# Categorical variables
smoking = np.random.choice([0, 1], size=100)  # 0=No, 1=Yes
disease = np.random.choice([0, 1], size=100)  # 0=No, 1=Yes

# -------------------------------------------------
# 1. Hypotheses
# -------------------------------------------------

print("\n1. Hypotheses:")
print("H0: Smoking has no effect on Disease.")
print("H1: Smoking affects Disease.")

print("H0: Mean BMI is equal across groups.")
print("H1: Mean BMI differs across groups.")

# -------------------------------------------------
# 2. Confidence Interval (Age)
# -------------------------------------------------

mean_age = np.mean(age)
std_age = np.std(age, ddof=1)
n = len(age)

confidence = 0.95
t_critical = stats.t.ppf((1 + confidence) / 2, df=n-1)
margin_error = t_critical * (std_age / np.sqrt(n))

ci_lower = mean_age - margin_error
ci_upper = mean_age + margin_error

print("\n2. 95% Confidence Interval for Age:")
print("Mean Age:", mean_age)
print("CI:", (ci_lower, ci_upper))

# -------------------------------------------------
# 3 & 4. T-Test (BMI: Smokers vs Non-Smokers)
# -------------------------------------------------

bmi_smokers = bmi[smoking == 1]
bmi_non_smokers = bmi[smoking == 0]

t_stat, p_value = stats.ttest_ind(bmi_smokers, bmi_non_smokers)

print("\n3 & 4. T-Test (BMI Smokers vs Non-Smokers)")
print("T-Statistic:", t_stat)
print("P-Value:", p_value)

if p_value < 0.05:
    print("Reject H0: Significant BMI difference.")
else:
    print("Fail to Reject H0: No significant difference.")

# -------------------------------------------------
# 5. Chi-Square Test (Smoking vs Disease)
# -------------------------------------------------

table = np.zeros((2, 2))

for i in range(len(smoking)):
    table[smoking[i], disease[i]] += 1

chi2, p, dof, expected = stats.chi2_contingency(table)

print("\n5. Chi-Square Test")
print("Chi2:", chi2)
print("P-value:", p)

if p < 0.05:
    print("Reject H0: Smoking and Disease are related.")
else:
    print("Fail to Reject H0: No relationship.")

# -------------------------------------------------
# 6. ANOVA (Age Groups vs Disease)
# -------------------------------------------------

young = age[age < 40]
middle = age[(age >= 40) & (age < 60)]
old = age[age >= 60]

f_stat, p_anova = stats.f_oneway(young, middle, old)

print("\n6. ANOVA Test (Age Groups)")
print("F-Statistic:", f_stat)
print("P-value:", p_anova)

if p_anova < 0.05:
    print("Reject H0: Age groups differ significantly.")
else:
    print("Fail to Reject H0: No significant difference.")

# -------------------------------------------------
# 7. Covariance & Correlation (Age vs BMI)
# -------------------------------------------------

covariance = np.cov(age, bmi)[0][1]
correlation = np.corrcoef(age, bmi)[0][1]

print("\n7. Covariance & Correlation")
print("Covariance:", covariance)
print("Correlation:", correlation)

# -------------------------------------------------
# 8. Final Conclusion
# -------------------------------------------------

print("\n8. All statistical tests completed successfully.")