import numpy as np
from skimage import draw
import matplotlib.pyplot as plt
from copy import deepcopy


class Track:
    pixel_values = {
        "valid": 255,
        "out_of_bounds": 0,
        "start_line": 200,
        "finish_line": 211,
        "checkpoints": [idx for idx in range(201, 211)],
    }

    def __init__(self, filepath):
        self.env = deepcopy(plt.imread(filepath)[:, :, 0])
        self.start_line = self.get_value_locations(
            self.pixel_values["start_line"], as_lists=True
        )
        self.finish_line = self.get_value_locations(
            self.pixel_values["finish_line"], as_lists=True
        )
        self.checkpoints = [
            self.get_value_locations(cp_v, as_lists=True)
            for cp_v in self.pixel_values["checkpoints"]
        ]

        valid = self.get_value_locations(self.pixel_values["valid"])
        out_of_bounds = self.get_value_locations(self.pixel_values["out_of_bounds"])

        for point in valid:
            self.env[point[0]][point[1]] = 255
        for point in out_of_bounds:
            self.env[point[0]][point[1]] = 0

        checkpoint_centers = [np.mean(cp, 0) for cp in self.checkpoints]
        start_center = np.mean(self.start_line, 0).reshape((1, 2))
        finish_center = np.mean(self.finish_line, 0).reshape((1, 2))
        centers = np.vstack((start_center, checkpoint_centers, finish_center))

        self.checkpoint_distances = [
            np.linalg.norm(centers[idx] - centers[idx + 1])
            for idx in range(len(centers) - 1)
        ]

    def get_value_locations(self, value, as_lists=True):
        where = np.where(self.env == value)
        locations = np.column_stack((where[0], where[1]))
        return [list(l) for l in locations] if as_lists else locations

    def pick_start(self):
        idx = np.random.choice(np.arange(len(self.start_line)))
        return self.start_line[idx]

    def is_location_valid(self, location, return_value=False):
        x = int(location[0])
        y = int(location[1])
        max_x, max_y = self.env.shape
        if x > max_x - 1:
            x = max_x - 1
        elif x < 0:
            x = 0
        if y > max_y - 1:
            y = max_y - 1
        elif y < 0:
            y = 0

        if return_value:
            return self.env[x][y] != self.pixel_values["out_of_bounds"], self.env[x][y]
        else:
            return self.env[x][y] != self.pixel_values["out_of_bounds"]

    def plot_lines(self, route_ends, value):
        if route_ends == self.start_line or route_ends == self.finish_line:
            value += 3
        route = euclidean_path(route_ends[0], route_ends[1])
        for point in route:
            self.plot_point(point, value)

    def plot_route(self, route, value):
        for point in route:
            self.plot_point(point, value)

    def plot_point(self, point, value):
        self.env[int(point[0])][int(point[1])] = value

    def show(self):
        plt.figure(figsize=(10, 7), num="Track for Generation")
        plt.imshow(self.env, cmap="gray")
        plt.axis("off")
        plt.show()

    def check_move_over_checkpoint(self, move, checkpoint):
        checkpoint_path = euclidean_path(checkpoint[0], checkpoint[1])
        agent_path = euclidean_path(move[0], move[1])

        for check_point in checkpoint_path:
            for agent_point in agent_path:
                if check_point == agent_point:
                    return True
        return False

    def get_friction_coefficient(self, location):
        dry_COF = 0.75
        wet_COF = 0.45
        snow_COF = 0.25
        icy_COF = 0.15

        loc_x = int(location[0])
        loc_y = int(location[1])

        if self.env[loc_x][loc_y] == 1:
            return dry_COF
        elif self.env[loc_x][loc_y] == 2:
            return wet_COF
        elif self.env[loc_x][loc_y] == 3:
            return snow_COF
        elif self.env[loc_x][loc_y] == 4:
            return icy_COF
        else:
            return dry_COF


def euclidean_distance(a, b):
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def euclidean_path(a, b):
    path = []
    x0, y0 = a
    x1, y1 = b

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x = x0
    y = y0

    n = int(1 + dx + dy)

    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1

    error = dx - dy
    dx *= 2
    dy *= 2

    for _ in range(n):
        path.append((x, y))
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx

    return path


def check_checkpoint_passed(agent, checkpoint):
    checkpoint_path = [list(cp) for cp in checkpoint]
    agent_path = euclidean_path(agent.prev_location[-2], agent.prev_location[-1])

    intersect = set([tuple(row) for row in checkpoint_path]).intersection(
        [tuple(row) for row in agent_path]
    )

    return True if len(intersect) > 0 else False


def show_results(results):
    generation_num = [r[0] for r in results]
    average_fitness = [r[2] for r in results]
    highest_fitness = [r[1] for r in results]
    finished_agents = [r[3] for r in results]

    fig, (average, highest, finished) = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Fitness Results From All Generations")
    
    average.plot(generation_num, average_fitness)
    average.set_title("Average Fitness")
    average.set_xlabel("Generation")
    average.set_ylabel("Fitness")
    average.grid(True)
    average.legend(["Average Fitness"])

    highest.plot(generation_num, highest_fitness)
    highest.set_title("Highest Fitness")
    highest.set_xlabel("Generation")
    highest.set_ylabel("Fitness")
    highest.grid(True)
    highest.legend(["Highest Fitness"])

    finished.plot(generation_num, finished_agents)
    finished.set_title("Finished Agents")
    finished.set_xlabel("Generation")
    finished.set_ylabel("Number of Agents")
    finished.grid(True)
    finished.legend(["Finished Agents"])

    plt.tight_layout(pad=3.0)
    plt.show()


# Not in use. Code to create predefined circle track.
def generate_circle_track(width, height):
    env = np.zeros((width, height))
    title = ""

    center_width = width // 2
    center_height = height // 2
    outer_radius = width // 4
    inner_radius = width // 4.2

    checkpoint_angle_1125 = np.pi / 16  # 11.25-degree angle
    checkpoint_angle_225 = np.pi / 8  # 22.5-degree angle
    checkpoint_angle_3375 = (np.pi / 16) * 3  # 33.75-degree angle
    checkpoint_angle_45 = np.pi / 4  # 45-degree angle
    checkpoint_angle_5625 = (np.pi / 16) * 5  # 56.25-degree angle
    checkpoint_angle_675 = (np.pi / 8) * 3  # 67.5-degree angle
    checkpoint_angle_7875 = (np.pi / 16) * 7  # 78.75-degree angle

    outer = draw.disk([center_width, center_height], outer_radius)
    inner = draw.disk([center_width, center_height], inner_radius)
    env[outer] = 1
    env[inner] = 0

    start = [center_width - outer_radius, center_height], [
        center_width - inner_radius,
        center_height,
    ]
    finish = [center_width + outer_radius, center_height], [
        center_width + inner_radius,
        center_height,
    ]

    checkpoint1 = generate_circle_checkpoint(
        "l", "u", checkpoint_angle_1125, width, height
    )
    checkpoint2 = generate_circle_checkpoint(
        "l", "u", checkpoint_angle_225, width, height
    )
    checkpoint3 = generate_circle_checkpoint(
        "l", "u", checkpoint_angle_3375, width, height
    )
    checkpoint4 = generate_circle_checkpoint(
        "l", "u", checkpoint_angle_45, width, height
    )
    checkpoint5 = generate_circle_checkpoint(
        "l", "u", checkpoint_angle_5625, width, height
    )
    checkpoint6 = generate_circle_checkpoint(
        "l", "u", checkpoint_angle_675, width, height
    )
    checkpoint7 = generate_circle_checkpoint(
        "l", "u", checkpoint_angle_7875, width, height
    )

    checkpoint8 = [center_width, center_height - inner_radius], [
        center_width,
        center_height - outer_radius,
    ]

    checkpoint9 = generate_circle_checkpoint(
        "r", "u", checkpoint_angle_7875, width, height
    )
    checkpoint10 = generate_circle_checkpoint(
        "r", "u", checkpoint_angle_675, width, height
    )
    checkpoint11 = generate_circle_checkpoint(
        "r", "u", checkpoint_angle_5625, width, height
    )
    checkpoint12 = generate_circle_checkpoint(
        "r", "u", checkpoint_angle_45, width, height
    )
    checkpoint13 = generate_circle_checkpoint(
        "r", "u", checkpoint_angle_3375, width, height
    )
    checkpoint14 = generate_circle_checkpoint(
        "r", "u", checkpoint_angle_225, width, height
    )
    checkpoint15 = generate_circle_checkpoint(
        "r", "u", checkpoint_angle_1125, width, height
    )

    checkpoints = [
        start,
        checkpoint1,
        checkpoint2,
        checkpoint3,
        checkpoint4,
        checkpoint5,
        checkpoint6,
        checkpoint7,
        checkpoint8,
        checkpoint9,
        checkpoint10,
        checkpoint11,
        checkpoint12,
        checkpoint13,
        checkpoint14,
        checkpoint15,
        finish,
    ]

    return Track(env, title, start, finish, checkpoints)


# Not in use. Code to create predefined circle track.
def generate_circle_checkpoint(lr, ud, angle, width, height):
    center_width = width // 2
    center_height = height // 2
    outer_radius = width // 4
    inner_radius = width // 4.2
    checkpoint_length = outer_radius - inner_radius

    if lr == "l":
        r = -1
    else:
        r = 1

    if ud == "u":
        d = -1
    else:
        d = 1

    checkpoint_start_x = int(center_width + (r * inner_radius) * np.cos(angle))
    checkpoint_start_y = int(center_height + (d * inner_radius) * np.sin(angle))

    checkpoint_end_x = int(
        center_width + (r * (inner_radius + checkpoint_length)) * np.cos(angle)
    )
    checkpoint_end_y = int(
        center_height + (d * (inner_radius + checkpoint_length)) * np.sin(angle)
    )

    return [checkpoint_start_x, checkpoint_start_y], [
        checkpoint_end_x,
        checkpoint_end_y,
    ]
