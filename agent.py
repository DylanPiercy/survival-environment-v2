import random
import physics
import numpy as np
from neural_network import NeuralNetwork


class Car:
    def __init__(
        self,
        mass=None,
        speed=None,
        acceleration=None,
        braking=None,
        grip=None,
        fuel_type=None,
        fuel_volume=None,
        steer_angle=None,
        wheel_base=None,
        view_range=None,
        n_in=None,
        n_h=None,
        n_out=4,
        activation="relu",
        is_crossover=False,
    ):
        self.mass = mass
        self.top_speed = speed
        self.max_acceleration = acceleration
        self.max_braking = braking
        self.grip_strength = grip
        self.fuel_type = fuel_type
        self.start_fuel_vol = fuel_volume
        self.max_steering_angle = steer_angle
        self.wheel_base = wheel_base
        self.view_range = view_range

        self.reset()

        if not is_crossover:
            self.brain = NeuralNetwork(n_in, n_h, n_out, activation=activation)

    def reset(self):
        self.current_heading = 0
        self.current_speed = 0
        self.fuel_tank_volume = self.start_fuel_vol
        self.has_crashed = False
        self.is_finished = False
        self.fitness = 0
        self.location = None
        self.prev_location = []  
        self.checkpoints_passed = []

    def update_coordinates(self, new_coord):
        new_coord = [int(new_coord[0]), int(new_coord[1])]
        self.location = new_coord
        self.prev_location += [new_coord]

    def update(self, move):
        location = list(self.location).copy()
        location[0] -= move[0]
        location[0] += move[1]

        location[1] -= move[2]
        location[1] += move[3]
        self.update_coordinates(location)
        self.current_speed += move[2] - move[3]
        self.fuel_tank_volume -= move[0] + move[1] + move[2] + move[3]

    def get_vision_vectors(self, env):
        vision_vectors = []
        directions = [
            (-1, 0),  # Left
            (-1, -1), # Diagonal: Top-Left
            (0, -1),   # Up
            (1, -1),  # Diagonal: Top-Right
            (1, 0),   # Right
            (1, 1),   # Diagonal: Bottom-Right
            (0, 1),  # Down
            (-1, 1)]  # Diagonal: Bottom-Left
    
        for dx, dy in directions:
            x, y = self.location
            iter = 0
            while True:
                x += dx
                y += dy
                valid, value = env.is_location_valid([x, y], return_value=True)

                if not valid:
                    x -= dx
                    y -= dy
                    break
            
                # To plot the vision vectors unhash the below line
                # env.plot_point([x, y], 50)

                iter += 1
            vector = [iter]
            vision_vectors += [vector]

        return np.hstack(vision_vectors).reshape((1, -1))

    def make_decision(self, env):
        vision_vectors = self.get_vision_vectors(env)
        weightings = self.brain(vision_vectors)
        return np.round(self.view_range * weightings)[0]
    
    def make_decision_old(self, env, iteration):    
        view_box = self.view_range
        agent_location = self.location
        array_of_locations = []

        top_height = agent_location[1] - view_box[2]
        left_width = agent_location[0] - view_box[0]

        for i in range(view_box[2] + view_box[3] + 1):
            for j in range(view_box[0] + view_box[1] + 1):
                array_of_locations.append([left_width + j, top_height + i])

        array_of_locations.remove(list(agent_location))
        array_of_locations = [location for location in array_of_locations if env.is_location_valid(location)]

        if iteration == 0:
            new_array_of_locations = [location for location in array_of_locations if location[1] <= agent_location[1]]
            decision = random.choice(new_array_of_locations)
        else:
            decision = random.choice(array_of_locations)

        move = physics.calc_move_from_point(decision, agent_location)
        return move

    def speed_up(self, acceleration):
        self.current_speed += acceleration
        self.fuel_tank_volume -= acceleration

    def speed_down(self, acceleration):
        self.current_speed -= acceleration
        if self.current_speed < 0:
            self.current_speed = 0

    def brake(self, braking):
        self.current_speed *= 1 - braking

    def set_new_heading(self, angle_change):
        current_heading = self.current_heading
        new_heading = current_heading + angle_change

        if new_heading > 360:
            new_heading -= 360
        elif new_heading < 0:
            new_heading += 360

        self.current_heading = new_heading

    def __str__(self):
        return (
            "¬ Mass = %d, Top Speed = %d, Max Acceleration = %d, Max Braking = %f, Max Grip Strength = %f, " +
            "\n¬ Fuel Type = %s, Fuel Volume = %d, Wheel Base = %d, Steer Angle = %d, " +
            "\n¬ Fitness = %f"
        ) % (
            self.mass,
            self.top_speed,
            self.max_acceleration,
            self.max_braking,
            self.grip_strength,
            self.fuel_type,
            self.fuel_tank_volume,
            self.wheel_base,
            self.max_steering_angle,
            self.fitness
        )


def create_random_car(config):
    fuel_type = random.choice(["petrol", "diesel"])
    fuel_vol = random.randint(50000, 100000)
    
    if fuel_type == "petrol":
        max_top_speed = 20
        max_max_acceleration = 7
    else:
        max_top_speed = 15
        max_max_acceleration = 5

    top_speed = random.randint(1, max_top_speed)
    max_acceleration = random.randint(1, max_max_acceleration)

    mass = random.randint(200, 2000)
    max_grip = mass / 2000
    max_brake = mass / 2000
    if max_brake > 0.9:
        max_brake = 0.9

    grip = random.uniform(0.1, max_grip)
    braking = random.uniform(max_brake, 0.9)

    fuel_type = random.choice(["petrol", "diesel"])
    fuel_vol = random.randint(50000, 100000)
    steer_angle = random.randint(1, 40)
    wheel_base = random.randint(1, 6)
    view_range = [4] * 4

    car = Car(
        mass,
        top_speed,
        max_acceleration,
        braking,
        grip,
        fuel_type,
        fuel_vol,
        steer_angle,
        wheel_base,
        view_range,
        n_in=config["n_in"],
        n_h=config["n_h"],
        n_out=config["n_out"],
        activation=config["activation"],
    )

    car.current_speed = max_acceleration
    car.fuel_tank_volume = fuel_vol
    return car
