import pandas as pd
import scipy.stats as stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
group1=[23,25,29,34,30]
group2=[19,20,22,24,25]
group3=[15,18,20,21,17]
group4=[28,24,26,30,29]
data=pd.DataFrame({'value':group1+group2+group3+group4,'group':['group1']*len(group1)+['group2']*len(group2)+['group3']*len(group3)+['group4']*len(group4)})
f_statistic, p_value = stats.f_oneway(group1, group2, group3, group4)
print("one-way ANOVA :")
print("F-statistic:", f_statistic)
print("p-value:", p_value)
tukey_result = pairwise_tukeyhsd(data['value'], data['group'])
print("\n Tukey_kramer post-hoc test:")
print(tukey_result)