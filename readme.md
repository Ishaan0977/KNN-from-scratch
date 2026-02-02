# K-Nearest Neighbors (KNN) from Scratch

This project implements the **K-Nearest Neighbors (KNN)** algorithm from scratch using **NumPy**, without using any machine learning libraries such as scikit-learn.  
The goal is to understand how **instance-based (lazy) learning** works using **distance metrics and majority voting**.

---

## Problem Statement

Given training data points:

X = [[1], [2], [3], [6], [7], [8]]  
y = [0, 0, 0, 1, 1, 1]

Where:

0 → Class 0  
1 → Class 1  

For a new test point:

x_test = [10]

The model must predict the class of the test point by **finding the nearest neighbors** in the training data — without learning explicit parameters.

---

## Learning Algorithm

The model follows these steps:

1. Compute the **Euclidean distance** between the test point and all training points  
2. Sort the distances in ascending order  
3. Select the top **K nearest neighbors**  
4. Perform **majority voting** on their labels  

K value used:

k = 3

---

## What this project demonstrates

- How distance-based learning works  
- Why KNN is called a **lazy learning algorithm**  
- How the choice of K affects predictions  
- How similarity drives classification decisions  

---

## How to Run

```bash
python knn.py
```

Author: Ishaan Sharma
