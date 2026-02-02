import numpy as np

# Training Data
X_train = np.array([[1],[2],[3],[6],[7],[8]])

y_train = np.array([0, 0, 0, 1, 1, 1])

# Test Point
x_test = np.array([10])

# K value
k = 3

# Step 1: Compute distances
distances = np.sqrt(np.sum((X_train - x_test) ** 2, axis=1))

# Step 2: Sort distances
sorted_indices = np.argsort(distances) # gives index values

# Step 3: Select K nearest
k_nearest_indices = sorted_indices[:k]
k_nearest_labels = y_train[k_nearest_indices]

# Step 4: Majority Vote
prediction = np.bincount(k_nearest_labels).argmax()

print("Predicted class:", prediction)
