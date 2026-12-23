# Logistic Regression from Scratch (Python)

A simple implementation of **binary logistic regression from scratch** using only Python's built-in `math` module.

This project demonstrates the complete process of training a logistic regression model without using machine learning libraries such as NumPy or scikit-learn. The implementation covers probability prediction, loss calculation, gradient computation, and parameter updates using gradient descent.

The purpose of this project is to understand the mathematical working behind logistic regression by implementing each step manually.

---

# Project Objective

The goal of this project is to answer the following research question:

**Can programming experience predict whether a person successfully completes a programming task?**

The problem is a **binary classification problem**:

- Class 0 → Programming task not completed successfully
- Class 1 → Programming task completed successfully

Logistic regression is suitable because the output is a probability of belonging to one of two classes.

---

# Dataset

This project uses the **Programming Task** dataset containing **25 observations**.

The dataset contains:

- **Input feature (X):** Programming experience
- **Target variable (Y):**
  - 0 = Task not completed successfully
  - 1 = Task completed successfully

The original dataset represents programming experience in **months**. In this implementation, the values were converted from months to **years** by dividing each value by 12.

This conversion only changes the measurement unit and does not change the information in the dataset. Using smaller numerical values also makes the gradient descent updates easier to observe within a smaller number of iterations.

## Dataset Source

Kutner, M. H., Nachtsheim, C. J., Neter, J., & Li.

*Applied Linear Statistical Models* (Logistic Regression chapter)

Dataset accessed through the University of South Carolina Department of Statistics:

https://people.stat.sc.edu/hitchcock/programmingtasksasexample704.txt

---

# Project Structure

```
logistic-regression-from-scratch/
│
├── logistic_regression.py
└── README.md
```

---

# Methodology

The model follows these steps:

1. Calculate the linear score
2. Convert the score into probability using sigmoid
3. Calculate prediction error using cross-entropy loss
4. Calculate gradients
5. Update parameters using gradient descent
6. Repeat for multiple iterations

---

# Model Implementation

## 1. Linear Model

The first step calculates the linear combination:

```
z = α₀ + α₁x
```

where:

- α₀ = intercept
- α₁ = coefficient
- x = programming experience in years

---

## 2. Sigmoid Function

The sigmoid function converts the linear output into a probability:

```
σ(z) = 1 / (1 + e^(-z))
```

The output is always between 0 and 1.

Example:

```
0.80 → 80% probability of successful completion
```

---

## 3. Cross-Entropy Loss

The model uses binary cross-entropy to measure prediction error.

Formula:

```
Loss = -(y log(ŷ) + (1-y) log(1-ŷ))
```

where:

- y = actual class
- ŷ = predicted probability

The average loss across all samples is used to evaluate training progress.

---

## 4. Gradient Calculation

The gradient term for each observation is:

```
ŷ - y
```

The parameter gradients are calculated as:

```
dJ/dα₀ = Σ(ŷ - y)

dJ/dα₁ = Σ(x(ŷ - y))
```

These gradients show how the parameters should change to reduce the loss.

---

## 5. Gradient Descent Update

The parameters are updated using:

```
α = α - learning_rate × gradient
```

The model repeats this process during training iterations.

---

# Choosing Learning Rate

Different learning rates were tested and compared using the average loss after 50 iterations.

| Learning Rate | Loss at Iteration 50 | Observation |
|--------------|----------------------|-------------|
| 0.01 | 0.5870 | Slow decrease |
| 0.05 | 0.5146 | Faster |
| **0.10** | **0.5092** | Lowest tested |

The learning rate **0.1** was selected because it produced the lowest loss among the tested values.

---

# Training Configuration

The model starts with:

```
Alpha0 = 0
Alpha1 = 0
```

Training settings:

- Learning rate: **0.1**
- Number of iterations: **50**

During each iteration, the program stores:

- Alpha values before update
- z values
- Predicted probabilities
- Individual losses
- Average loss
- Gradient values
- Updated alpha values

---

# Training Progress

The loss decreased during training:

| Iteration | Average Loss |
|----------|--------------|
| 1 | 0.6931 |
| 10 | 0.5503 |
| 25 | 0.5145 |
| 50 | 0.5092 |

The decreasing loss shows that the model improved its parameters through gradient descent.

---

# Final Model

After 50 iterations, the learned logistic regression equation is:

```
z = -2.89 + 1.84x
```

The probability prediction is calculated as:

```
P(y=1) = 1 / (1 + e^(-z))
```

where:

- x = programming experience in years
- z = linear score before sigmoid conversion

---

# Viewing Results

After training completes, the program asks the user which iteration they want to inspect.

Example:

```
Training completed.
Total iterations: 50

Which iteration do you want to see?

25
```

The selected iteration displays:

- Parameters before update
- Average loss
- Gradient values
- Parameters after update

Example:

```
==================================================
Iteration 25
==================================================

Alpha before update:
Alpha0 = -1.52
Alpha1 = 1.01

Average cross-entropy loss:
0.5145

Gradient:
dJ/d Alpha0 = ...
dJ/d Alpha1 = ...

Alpha after update:
Alpha0 = ...
Alpha1 = ...
```

---

# Technologies Used

- Python 3
- Python `math` module

No external machine learning libraries were used.

---

# Learning Outcomes

This project demonstrates:

- Binary classification using logistic regression
- Sigmoid probability transformation
- Cross-entropy loss calculation
- Gradient descent optimization
- Manual parameter updating
- Understanding the internal mathematics of machine learning models

---

# Purpose

This project was created as a learning implementation of logistic regression. Instead of using ready-made machine learning libraries, every step of the algorithm was manually implemented to understand how predictions, loss calculation, gradients, and parameter updates work together during model training.