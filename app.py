import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('Titanic-Dataset.csv')


print(df.head())
print(df.info())
print(df.describe())


print("\nMissing Values:\n", df.isnull().sum())


plt.figure(figsize=(5,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

plt.figure(figsize=(5,4))
sns.countplot(x='Sex', data=df)
plt.title("Gender Count")
plt.show()

plt.figure(figsize=(5,4))
sns.countplot(x='Pclass', data=df)
plt.title("Passenger Class Count")
plt.show()

plt.figure(figsize=(5,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

plt.figure(figsize=(5,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Class")
plt.show()


df.hist(figsize=(10,8))
plt.show()


plt.figure(figsize=(5,4))
sns.boxplot(y=df['Age'])
plt.title("Age Boxplot")
plt.show()

plt.figure(figsize=(5,4))
sns.boxplot(y=df['Fare'])
plt.title("Fare Boxplot")
plt.show()


plt.figure(figsize=(6,4))
sns.scatterplot(x='Age', y='Fare', hue='Survived', data=df)
plt.title("Age vs Fare")
plt.show()


plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


print("\n--- KEY INSIGHTS ---")
print("1. Females have higher survival rate than males.")
print("2. 1st class passengers survived more than others.")
print("3. Higher fare is associated with higher survival.")
print("4. Younger passengers had slightly better survival chances.")
print("5. Most passengers traveled alone (low SibSp & Parch).")