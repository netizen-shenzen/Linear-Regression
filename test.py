from math_functions import loss, actualisation
from time import time

data_list = []
a_to_find = 0.4
b_to_find = 3
learning_rate = 0.0001
epoch = 1500000

a_model = 0.41
b_model = 3.1

print("data_generation ...")
for i in range(20):
    data_list.append((i, a_to_find * i + b_to_find))

print(f"[Initial parameters]: a = {a_model} | b = {b_model}")
print(f"[Target parameters] : a = {a_to_find} | b = {b_to_find}")

print(["Training ..."])

start = time()

for i in range(epoch):
    l, l_a, l_b = loss(data_list, a_model, b_model)
    a_model, b_model = actualisation(a_model, b_model, l_a, l_b, learning_rate)
    print(f"\rProgression : {i / epoch * 100:.2f}%", end="", flush=True)

end = time()
print("")
print(f"[Training time]   : {end - start} seconds")

a_diff = abs(a_model - a_to_find)
b_diff = abs(b_model - b_to_find)

print(f"[Final parameters]: a = {a_model} | b = {b_model}")
print(f"[Difference]      : a_diff = {a_diff}  | b_diff = {b_diff}")
print(f"[Difference (%)]  : a_diff = {a_diff / a_to_find * 100} %  | b_diff = {b_diff / b_to_find * 100} %")
print(f"[Final loss]      : Loss = {l}")
