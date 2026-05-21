import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('../data/customer_data.csv')

# Select important features
features = [
    'AnnualIncome',
    'SpendingScore',
    'PurchaseFrequency',
    'AverageOrderValue'
]

X = df[features]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply KMeans clustering
kmeans = KMeans(n_clusters=3, random_state=42)

df['Segment'] = kmeans.fit_predict(X_scaled)

# Save output
df.to_csv('../outputs/segmented_customers.csv', index=False)

# Visualization
plt.figure(figsize=(8,6))

plt.scatter(
    df['AnnualIncome'],
    df['SpendingScore'],
    c=df['Segment'],
    cmap='viridis',
    s=100
)

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segmentation')

plt.savefig('../outputs/customer_segments.png')

print(df.head())
print("Project Completed Successfully!")