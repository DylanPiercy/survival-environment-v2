import agent
from agent import *
from copy import deepcopy


def generate_population(size, config):
    population = []
    for i in range(size):
        population.append(agent.create_random_car(config))
    return population


def brain_crossover(p1, p2):
    weights, bias = [None] * len(p1.brain.weights), [None] * len(p1.brain.bias)
    for idx in range(len(weights)):
        weights[idx] = (p1.brain.weights[idx] + p2.brain.weights[idx]) / 2
        bias[idx] = (p1.brain.bias[idx] + p2.brain.bias[idx]) / 2
    return weights, bias


def mutate_brain(weights, bias, mutation_intensity):

    for idx in range(len(weights)):

        weights[idx] += (
            (np.random.normal(weights[idx].mean(),
                            weights[idx].std(), 
                            weights[idx].shape) - 0.5)  * mutation_intensity
        )      

        bias[idx] += (np.random.normal(bias[idx].mean(), 
                                        bias[idx].std(), 
                                        bias[idx].shape) - 0.5) * mutation_intensity
  
    return weights, bias


def new_generation(population, keep_percentage, crossover_rate, mutation_intensity, mutation_rate):
    top_agents = fitness(population, keep_percentage)
    parents = []
    for _ in range(len(top_agents)):
        p1, p2 = np.random.choice(top_agents, 2, replace=False)

        if np.random.random()<crossover_rate:
            child = crossover(p1, p2)
            cw, cb = brain_crossover(p1, p2)
            child.brain = deepcopy(p1.brain)
            child.brain.weights = cw
            child.brain.bias = cb
            parents += [child]

    top_agents.extend(parents)
    for _ in range(len(population) - len(top_agents)):
        p1, p2 = np.random.choice(top_agents, 2, replace=False)
        
        child = crossover(p1, p2)
        cw, cb = brain_crossover(p1, p2)
        child.brain = deepcopy(p1.brain)
        child.brain.weights = cw
        child.brain.bias = cb
        top_agents += [child]

    for idx, agent in enumerate(top_agents):
        if np.random.random() < mutation_rate:

            agent = mutate(agent)
            cw, cb = mutate_brain(agent.brain.weights, agent.brain.bias, mutation_intensity)
            agent.brain.weights = cw
            agent.brain.bias = cb

            top_agents[idx] = agent
    return top_agents


def fitness(population, percentage):
    n_cars = int(len(population) * (percentage/100))
    to_keep = np.argsort([a.fitness for a in population])[::-1][:n_cars]
    top_n = [None] * n_cars
    for idx, pop_idx in enumerate(to_keep):
        top_n[idx] = population[pop_idx]
        top_n[idx].reset()
    return top_n


def select_parents(population):
    parent1 = random.choice(population)
    population.remove(parent1)
    parent2 = random.choice(population)
    population.remove(parent2)
    return parent1, parent2, population


def crossover(parent1, parent2):
    child = Car(is_crossover=True)
    child.mass = random.choice([parent1.mass, parent2.mass])
    child.top_speed = random.choice([parent1.top_speed, parent2.top_speed])
    child.max_acceleration = random.choice(
        [parent1.max_acceleration, parent2.max_acceleration]
    )
    child.max_braking = random.choice([parent1.max_braking, parent2.max_braking])
    child.grip_strength = random.choice([parent1.grip_strength, parent2.grip_strength])

    child.fuel_type = random.choice([parent1.fuel_type, parent2.fuel_type])
    fuel_tank_vol = random.choice([parent1.start_fuel_vol, parent2.start_fuel_vol])
    child.fuel_tank_volume = fuel_tank_vol
    child.start_fuel_vol = fuel_tank_vol
    child.wheel_base = random.choice([parent1.wheel_base, parent2.wheel_base])
    child.max_steering_angle = random.choice(
        [parent1.max_steering_angle, parent2.max_steering_angle]
    )
    child.view_range = random.choice([parent1.view_range, parent2.view_range])
    return child


def mutate(child):
    child.mass += random.randint(-100, 100)
    if child.mass < 1:
        child.mass = 1
    elif child.mass > 5000:
        child.mass = 5000

    child.top_speed += random.randint(-10, 10)
    if child.top_speed < 1:
        child.top_speed = 1
    elif child.top_speed > 300:
        child.top_speed = 300

    child.max_acceleration += random.randint(-5, 5)
    if child.max_acceleration < 1:
        child.max_acceleration = 1
    elif child.max_acceleration > 20:
        child.max_acceleration = 20

    child.max_braking += random.uniform(-0.25, 0.25)
    if child.max_braking < 0.00001:
        child.max_braking = 0.00001
    elif child.max_braking > 1:
        child.max_braking = 1

    child.grip_strength += random.uniform(-0.25, 0.25)
    if child.grip_strength < 0.00001:
        child.grip_strength = 0.00001
    elif child.grip_strength > 1:
        child.grip_strength = 1

    fuel_scalar = random.uniform(0.75, 1.25)
    child.start_fuel_vol *= fuel_scalar
    child.fuel_tank_volume *= fuel_scalar

    child.max_steering_angle += random.randint(-5, 5)
    if child.max_steering_angle < 1:
        child.max_steering_angle = 1
    elif child.max_steering_angle > 90:
        child.max_steering_angle = 90

    # for i in range(4):
    #     child.view_range[i] += random.randint(-1, 1)
    #     if child.view_range[i] < 1:
    #         child.view_range[i] = 1
    #     elif child.view_range[i] > 3:
    #         child.view_range[i] = 3

    return child
