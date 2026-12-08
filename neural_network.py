import numpy as np

#DOING: making methods capatible w/ NN class and replacing my original neural network construction in main

class NN:
    def __init__(self, init_weight_val, hidden_layer_list, final_transform, x, y):
        self.weights = create_weight_list(init_weight_val, hidden_layer_list, x)
        self.x = x # where do you add 1s tho
        self.y = y
        if (final_transform == "tanh"):
            self.final_transform = lambda s: np.tanh(s)
            self.final_transform_prime = lambda s_: 1 - np.tanh(s_)**2 # can easily be generalized if our output isnt 1-d w/ np.eye, np.ones etc
        elif (final_transform == "I"):
            self.final_transform = lambda s: s
            self.final_transform_prime = lambda s_: 1
        elif (final_transform == "sign"):
            self.final_transform = lambda s: 1 if s > 0 else -1
            self.final_transform_prime = lambda s_: 0
        else:
            raise ValueError("output transforms may only be 'tanh', 'I', or 'sign'")

    def forward_prop_points(self):
        NN_x_layers = []
        for i in range(len(self.x)):
            NN_x_layers.append(forward_propogation(self, i))
        return NN_x_layers

    def back_prop_points(self, layers):
        NN_x_deltas = []
        for i in range(len(self.x)):
            NN_x_deltas.append(back_propogation(self, layers[i], i))
        return NN_x_deltas

    def gradient_points(self, layers, deltas):
        NN_x_sub_gradients = []
        for i in range(len(self.x)):
            NN_x_sub_gradients.append(sub_gradient(self, deltas[i], layers[i], i))
        return NN_x_sub_gradients

def create_weight_list(init_weight_val, hidden_layer_list, x): # inits all weights at the same val, hidden layers doesnt include final layer
    weight_list = []
    input_dim = len(x[-1])
    prev_dim = input_dim + 1
    for i in range(len(hidden_layer_list)):
        layer_list = []
        for j in range(hidden_layer_list[i]): # note that this is just a number
            w_i_j = np.array(prev_dim * [init_weight_val])
            layer_list.append(w_i_j)
        weight_list.append(layer_list)
        prev_dim = hidden_layer_list[i] + 1
    weight_list.append([np.array(prev_dim * [init_weight_val])]) # last layer
    return weight_list

def theta(signal):
    return np.tanh(signal)
    
def forward_propogation(NN, k):
    layers = [np.array(NN.x[k])]
    weights = NN.weights
    final_transform = NN.final_transform

    layers[0] = np.insert(layers[0], 0, 1)

    for i in range(len(weights)):
        if (i < len(weights) - 1):
            layers.append(np.array([1]))
            for j in range(len(weights[i])):
                layers[-1] = np.append(layers[-1], theta(weights[i][j] @ layers[-2]))
        else:
            layers.append(np.array([])) # d(last layer) = 1
            layers[-1] = np.append(layers[-1], final_transform(weights[-1][0] @ layers[-2]))

    return layers # TO DO: store signals as well, then make rest of computations use these

def print_neural_network_state(layers):
    print("curr. neural network")
    for i in range(len(layers)):
        layer = ""
        for j in range(len(layers[i])):
            layer += str(layers[i][j]) + " "
        print(layer)
    print()

def back_propogation(NN, layers_k, k): # TO DO: replace loops with np matrix operations
    layers = layers_k
    weights = NN.weights
    y = NN.y[k]
    theta_p = NN.final_transform_prime
    deltas = [[2 * (layers[-1][0] - y) * theta_p(weights[-1][0] @ layers[-2])]] # for efficiency, may want to just store the signals in a later iteration
    for i in range(len(weights)-1, 0, -1):
        delta_layer = []
        for j in range(1, len(layers[i])): # this can prob be done more cleanly... think of how to structure the algorithm in numpy
            j_delta_sum = 0
            for k_ in range(len(weights[i])):
                j_delta_sum += (1 - layers[i][j]**2) * deltas[-1][k_] * weights[i][k_][j]
            delta_layer.append(j_delta_sum)
        deltas.append(delta_layer)
    return deltas

def sub_gradient(NN, deltas_k, layers_k, k): # note that we have to average these eventually
    deltas = deltas_k
    layers = layers_k
    y = NN.y[k]

    ein_term = 0.25 * (layers[-1][0] - y)**2
    sub_gradients = []

    for i in range(len(layers) - 1, 0, -1): # again I think this can be done more efficiently
        layer_gradient = []
        delt_i = len(layers) - i - 1
        for j in range(len(deltas[delt_i])):
            sub_layer_gradient = []
            for k_ in range(len(layers[i-1])):
                sub_layer_gradient.append((1/4)*layers[i-1][k_] * deltas[delt_i][j])
            layer_gradient.append(sub_layer_gradient)
        sub_gradients.append(layer_gradient)

    return [sub_gradients, ein_term]

def print_gradient_term(gradient_term):
    sub_gradients = gradient_term[0]
    ein_term = gradient_term[1]
    print("gradients by layer")
    for i in range(len(sub_gradients)-1, -1, -1):
        layers_gradient = "["
        for j in range(len(sub_gradients[i])):
            layers_gradient_term = "["
            for k in range(len(sub_gradients[i][j])):
                layers_gradient_term += str(sub_gradients[i][j][k]) + ", "
            layers_gradient += layers_gradient_term + "] "
        print(layers_gradient + "]")
    print()
    print(f"Ein term - {ein_term}")

# check our gradient calc
def crude_gradient_check(NN):
    layers = NN.forward_prop_points() # this is only used for problem one, where we only deal with one point 
    Ein = (1/4)*(NN.y[-1] - layers[-1][-1][-1])**2
    crude_gradients = []
    for i in range(len(NN.weights)-1, -1, -1):
        layer_i_gradients = []
        for j in range(len(NN.weights[i])):
            parameter_ij_gradients = []
            for k in range(len(NN.weights[i][j])):
                NN.weights[i][j][k] += 0.0001
                layers_ = NN.forward_prop_points()
                Ein_ = (1/4)*(NN.y[-1] - layers_[-1][-1][-1])**2
                parameter_ij_gradients.append((Ein_ - Ein)/0.0001)
                NN.weights[i][j][k] -= 0.0001
            layer_i_gradients.append(parameter_ij_gradients)
        crude_gradients.append(layer_i_gradients)
    return [crude_gradients, Ein]


if __name__ == "__main__":
    nn = NN(0.15, [2], "tanh", [[2, 1]], [-1])
    layers = nn.forward_prop_points()
    deltas = nn.back_prop_points(layers)
    gradient_terms = nn.gradient_points(layers, deltas)
    for i in range(len(gradient_terms)):
        print_gradient_term(gradient_terms[i])
        print("perturbed gradient")
        print_gradient_term(crude_gradient_check(nn))

    print("===================")

    nn = NN(0.15, [2], "I", [[2, 1]], [-1])
    layers = nn.forward_prop_points()
    deltas = nn.back_prop_points(layers)
    gradient_terms = nn.gradient_points(layers, deltas)
    for i in range(len(gradient_terms)):
        print_gradient_term(gradient_terms[i])
        print("perturbed gradient")
        print_gradient_term(crude_gradient_check(nn))