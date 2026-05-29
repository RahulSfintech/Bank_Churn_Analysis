import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("D:\\projects_fin\\R programming\\BankChurn_Clean.csv")

print("Rows:", df.shape[0], "| Columns:", df.shape[1])

print(df.head())
print(df.dtypes)
print(df.describe().round(2))
print(df.isnull().sum())

churn_counts = df['Attrition_Flag'].value_counts()
churn_pct = df['Attrition_Flag'].value_counts(normalize=True) * 100
print(churn_counts)
print("Churn Rate:", round(churn_pct['Attrited Customer'], 2), "%")

df['Churned'] = (df['Attrition_Flag'] == 'Attrited Customer').astype(int)
print(df.columns)
print(df.groupby('Gender')['Churned'].mean().mul(100).round(2))
print(df.groupby('Income_Category')['Churned'].mean().mul(100).round(2).sort_values(ascending=False))
print(df.groupby('Card_Category')['Churned'].mean().mul(100).round(2).sort_values(ascending=False))

cols = ['Total_Trans_Ct', 'Total_Trans_Amt', 'Months_Inactive_12_mon',
        'Contacts_Count_12_mon', 'Avg_Utilization_Ratio']
print(df.groupby('Attrition_Flag')[cols].mean().round(2).T)

numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation = df[numeric_cols].corr()['Churned'].drop('Churned')
print(correlation.abs().sort_values(ascending=False).head(8).round(3))

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Bank Customer Churn Dashboard', fontsize=18, fontweight='bold')

RED   = '#E74C3C'
GREEN = '#2ECC71'
BLUE  = '#3498DB'

axes[0,0].pie(
    [churn_counts['Existing Customer'], churn_counts['Attrited Customer']],
    labels=['Existing', 'Attrited'],
    colors=[GREEN, RED],
    autopct='%1.1f%%',
    explode=(0, 0.08)
)
axes[0,0].set_title('Overall Churn vs Retention')

churned     = df[df['Churned'] == 1]['Total_Trans_Ct']
not_churned = df[df['Churned'] == 0]['Total_Trans_Ct']

axes[0,1].hist(not_churned, bins=30, alpha=0.6, color=GREEN, label='Existing')
axes[0,1].hist(churned,     bins=30, alpha=0.6, color=RED,   label='Attrited')
axes[0,1].set_title('Transaction Count Distribution')
axes[0,1].set_xlabel('Total Transactions')
axes[0,1].legend()

income_churn = df.groupby('Income_Category')['Churned'].mean().mul(100).sort_values()
axes[0,2].barh(income_churn.index, income_churn.values, color=BLUE)
axes[0,2].set_title('Churn Rate by Income Category')
axes[0,2].set_xlabel('Churn Rate (%)')

groups = [
    df[df['Churned'] == 0]['Months_Inactive_12_mon'],
    df[df['Churned'] == 1]['Months_Inactive_12_mon']
]
bp = axes[1,0].boxplot(groups, patch_artist=True, labels=['Existing', 'Attrited'])
bp['boxes'][0].set_facecolor(GREEN)
bp['boxes'][1].set_facecolor(RED)
axes[1,0].set_title('Months Inactive: Churned vs Existing')
axes[1,0].set_ylabel('Months Inactive')

card_churn = df.groupby('Card_Category')['Churned'].mean().mul(100).sort_values(ascending=False)
axes[1,1].bar(card_churn.index, card_churn.values, color=RED)
axes[1,1].set_title('Churn Rate by Card Category')
axes[1,1].set_ylabel('Churn Rate (%)')

churned_util     = df[df['Churned'] == 1]['Avg_Utilization_Ratio']
not_churned_util = df[df['Churned'] == 0]['Avg_Utilization_Ratio']
axes[1,2].hist(not_churned_util, bins=30, alpha=0.6, color=GREEN, label='Existing')
axes[1,2].hist(churned_util,     bins=30, alpha=0.6, color=RED,   label='Attrited')
axes[1,2].set_title('Credit Utilization Distribution')
axes[1,2].set_xlabel('Avg Utilization Ratio')
axes[1,2].legend()

plt.tight_layout()
plt.savefig('churn_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("Dashboard saved!")

churned_df  = df[df['Churned'] == 1]
existing_df = df[df['Churned'] == 0]

print("Churn Rate         :", round(churn_pct['Attrited Customer'], 1), "%")
print("Avg transactions (churned)  :", round(churned_df['Total_Trans_Ct'].mean()))
print("Avg transactions (existing) :", round(existing_df['Total_Trans_Ct'].mean()))
print("Avg utilization  (churned)  :", round(churned_df['Avg_Utilization_Ratio'].mean() * 100, 1), "%")
print("Avg utilization  (existing) :", round(existing_df['Avg_Utilization_Ratio'].mean() * 100, 1), "%")