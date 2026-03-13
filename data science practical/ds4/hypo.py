import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Set seed for reproducibility
np.random.seed(42)

# Generate two samples
sample1 = np.random.normal(loc=10, scale=2, size=30)
sample2 = np.random.normal(loc=12, scale=2, size=30)

# Perform two-sample independent t-test
t_statistic, p_value = stats.ttest_ind(sample1, sample2)
alpha = 0.05

# Print results
print("Results of two-sample t-test:")
print(f"T-statistic: {t_statistic:.4f}")
print(f"Degrees of freedom: {len(sample1) + len(sample2) - 2}")
print(f"P-value: {p_value:.4f}")

# Plot histograms
plt.hist(sample1, alpha=0.5, label='Sample 1', color='blue')
plt.hist(sample2, alpha=0.5, label='Sample 2', color='orange')

# Add mean lines
plt.axvline(np.mean(sample1), color='blue', linestyle='dashed', linewidth=2, label='Mean Sample 1')
plt.axvline(np.mean(sample2), color='orange', linestyle='dashed', linewidth=2, label='Mean Sample 2')

# Add title and labels
plt.title('Distribution of Sample 1 and Sample 2')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.legend()

# Display t-statistic on plot
plt.text((np.mean(sample1) + np.mean(sample2)) / 2,
         max(np.histogram(sample1)[0]) + 1,
         f"T-statistic: {t_statistic:.2f}\nP-value: {p_value:.4f}",
         ha='center', va='bottom', color='black', backgroundcolor='white')

plt.show()

# Hypothesis test conclusion
if p_value < alpha:
    print("Conclusion: There is significant evidence to reject the null hypothesis.")
    if np.mean(sample1) > np.mean(sample2):
        print("Interpretation: Sample 1 has a significantly higher mean than Sample 2.")
    else:
        print("Interpretation: Sample 2 has a significantly higher mean than Sample 1.")
else:
    print("Conclusion: Fail to reject the null hypothesis.")
    print("Interpretation: There is no significant difference between the means of Sample 1 and Sample 2.")
