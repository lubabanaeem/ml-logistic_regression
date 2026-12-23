import math

# -----------------------------
# Dataset
# -----------------------------

X = [
    1.17,
    2.42,
    0.50,
    2.08,
    1.50,
    0.33,
    1.50,
    1.00,
    1.83,
    0.50,
    2.50,
    0.92,
    2.50,
    0.42,
    1.67,
    1.08,
    0.75,
    2.67,
    2.00,
    1.08,
    1.58,
    0.33,
    2.33,
    1.83,
    0.67,
]

Y = [
    0,
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0,
    0,
    1,
    0,
    1,
    0,
    0,
    1,
    1,
    1,
]  # true labels


# -----------------------------
# Model functions
# -----------------------------


def calculate_z(alpha_0, alpha_1, x_values):

    z_values = []

    for x in x_values:
        z = alpha_0 + alpha_1 * x
        z_values.append(z)

    return z_values


def sigmoid(z):
    probability = 1 / (1 + math.exp(-z))
    return probability


def calculate_predictions(z_values):

    predictions = []

    for z in z_values:
        y_hat = sigmoid(z)
        predictions.append(y_hat)

    return predictions


# -----------------------------
# Loss functions
# -----------------------------


def calculate_sample_loss(y, y_hat):
    """
    Cross entropy loss for one sample
    """

    # small protection against log(0) two exceptions 1 or 0 , min for 1, max for 0
    epsilon = 1e-15

    y_hat = max(min(y_hat, 1 - epsilon), epsilon)

    loss = -(y * math.log(y_hat) + (1 - y) * math.log(1 - y_hat))

    return loss


def calculate_total_loss(y_values, predictions):
    """
    Average cross entropy loss
    """

    losses = []

    for y, y_hat in zip(y_values, predictions):
        loss = calculate_sample_loss(y, y_hat)
        losses.append(loss)

    average_loss = sum(losses) / len(losses)

    return losses, average_loss


# -----------------------------
# Gradient calculations
# -----------------------------


def calculate_gradient_term(predictions, y_values):

    gradient_terms = []

    for y_hat, y in zip(predictions, y_values):
        gradient_terms.append(y_hat - y)

    return gradient_terms


def calculate_gradients(x_values, gradient_terms):
    """
    Calculates:

     alpha0 = sum(y_hat - y)

     alpha1 = sum(x * (y_hat - y))
    """

    gradient_alpha_0 = sum(gradient_terms)

    gradient_alpha_1 = 0

    for x, term in zip(x_values, gradient_terms):
        gradient_alpha_1 += x * term

    gradient_alpha_1 = gradient_alpha_1

    return gradient_alpha_0, gradient_alpha_1


# -----------------------------
# Parameter update
# -----------------------------


def update_parameters(
    alpha_0, alpha_1, gradient_alpha_0, gradient_alpha_1, learning_rate
):

    new_alpha_0 = alpha_0 - learning_rate * gradient_alpha_0

    new_alpha_1 = alpha_1 - learning_rate * gradient_alpha_1

    return new_alpha_0, new_alpha_1


# -----------------------------
# Training
# -----------------------------


def train_logistic_regression(x_values, y_values, learning_rate, max_iterations):

    alpha_0 = 0
    alpha_1 = 0

    history = []

    for iteration in range(1, max_iterations + 1):

        z_values = calculate_z(alpha_0, alpha_1, x_values)

        predictions = calculate_predictions(z_values)

        sample_losses, average_loss = calculate_total_loss(y_values, predictions)

        gradient_terms = calculate_gradient_term(predictions, y_values)

        gradient_alpha_0, gradient_alpha_1 = calculate_gradients(
            x_values, gradient_terms
        )

        new_alpha_0, new_alpha_1 = update_parameters(
            alpha_0, alpha_1, gradient_alpha_0, gradient_alpha_1, learning_rate
        )

        iteration_result = {
            "iteration": iteration,
            "alpha_before": (alpha_0, alpha_1),
            "z_values": z_values,
            "predictions": predictions,
            "sample_losses": sample_losses,
            "average_loss": average_loss,
            "gradient_term": gradient_terms,
            "gradient": (gradient_alpha_0, gradient_alpha_1),
            "alpha_after": (new_alpha_0, new_alpha_1),
        }

        history.append(iteration_result)

        alpha_0 = new_alpha_0
        alpha_1 = new_alpha_1

        # stopping condition

    return history


# -----------------------------
# Display function
# -----------------------------


def format_values(values):
    return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def display_iteration(history, iteration_number):

    if not 1 <= iteration_number <= len(history):
        print("Iteration does not exist.")
        return

    result = history[iteration_number - 1]

    print("\n" + "=" * 50)
    print(f"Iteration {result['iteration']}")
    print("=" * 50)

    print("\nAlpha before update:")
    print(f"Alpha0 = {result['alpha_before'][0]:.4f}")
    print(f"Alpha1 = {result['alpha_before'][1]:.4f}")

    # print("\nPredicted probabilities (y_hat):")
    # print(format_values(result["predictions"]))

    print("\nAverage cross-entropy loss:")
    print(f"{result['average_loss']:.4f}")

    print("\nGradient:")
    print(f"dJ/d Alpha0 = {result['gradient'][0]:.4f}")
    print(f"dJ/d Alpha1 = {result['gradient'][1]:.4f}")

    print("\nAlpha after update:")
    print(f"Alpha0 = {result['alpha_after'][0]:.4f}")
    print(f"Alpha1 = {result['alpha_after'][1]:.4f}")


# -----------------------------
# Main program
# -----------------------------

history = train_logistic_regression(
    X,
    Y,
    learning_rate=0.1,
    max_iterations=50,
)


print("Training completed.")
print("Total iterations:", len(history))


iteration_to_view = int(input("Which iteration do you want to see? "))


display_iteration(history, iteration_to_view)
