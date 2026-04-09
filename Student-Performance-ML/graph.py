import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("student_data.csv")

# Histogram
df['previous_score'].hist()
plt.title("Score Distribution")
plt.show()

# Heatmap
sns.heatmap(df.corr(), annot=True)
plt.show()