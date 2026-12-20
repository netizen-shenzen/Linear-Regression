# Linear-Regression
Simple linear regression model to learn.

# How to use

You just need to run test.py. You can play on parameters direcly in the code (learning rate, epoch, target, data set size and initial parameters).

## Explanations 

### Linear regression

What is Linear Regression?

Linear regression is a statistical method used to understand the relationship between two variables and make predictions.

It works by finding the straight line that best represents the relationship between data points.

For example, imagine we want to predict house prices based on their size. By looking at the prices of houses with different surface areas, linear regression can identify a general trend and estimate the price of a new house.

In simple terms, linear regression helps us understand patterns in data and predict future values using a straight line.


### Cost Function and Gradient Descent

To build an accurate linear regression model, we need two important concepts: the Cost Function and Gradient Descent.

1. The Cost Function

The cost function measures how far our model's predictions are from the actual values.

In other words, it tells us how wrong our model is.

For linear regression, we commonly use the Mean Squared Error (MSE), which calculates the average of the squared differences between predicted and actual values.

The goal is simple: minimize the cost function to make our predictions as accurate as possible.

2. Gradient Descent

Gradient Descent is an optimization algorithm that helps us find the best parameters for our linear regression model.

It works by repeatedly adjusting the model's parameters (slope and intercept) to reduce the cost function.

Think of it as walking down a hill:

You start at a random position.
You look at which direction goes downhill.
You take a step in that direction.
You repeat until you reach the bottom, where the cost is minimized.
One important parameter is the Learning Rate, which controls the size of each step:

Too large: you might overshoot the minimum.
Too small: learning becomes very slow.
3. How They Work Together

The Cost Function tells us how inaccurate our model is, while Gradient Descent tells us how to improve it.

Together, they allow the model to progressively find the best-fitting line for our data.

