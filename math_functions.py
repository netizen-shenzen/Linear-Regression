def loss(data_list: list[tuple[float, float]], a: float, b: float):

    """ Calculates the loss function (l) and its gradient 
    (l_a, l_b) for linear regression."""

    l = 0
    l_a = 0
    l_b =0
    for e in data_list:
        x = e[0]
        y = e[1]
        l += (a*x + b - y) ** 2

        l_a += 2 * a * (a*x + b - y)
        l_b += 2 * (a*x + b - y)

    return l / len(data_list), l_a / len(data_list), l_b / len(data_list)

def actualisation(a, b, l_a, l_b, rate):
    """ Updates the parameters a and b using the gradients l_a and l_b and a learning rate."""
    new_a = a - rate * l_a
    new_b = b - rate * l_b
    return new_a, new_b


