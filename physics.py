import math
from environment import euclidean_distance, euclidean_path

gravity = 9.80665

# new physics function
def calc_step(agent, env, decision):
    # Get the agent's current location and speed
    agent_location = agent.location
    current_speed = agent.current_speed

    # Calculate move from decision
    move_dist = euclidean_distance(agent_location, decision)
    move = calc_move_from_point(decision, agent_location)

    # Calculate the angle of the move
    current_heading = agent.current_heading
    requested_heading = calc_move_angle(move)
    requested_angle_change = current_heading - requested_heading

    # Calculate the turn radius and the xy distance the agent wishes to travel
    turn_radius = calc_turn_radius(agent)
    x_dist = math.sin(math.degrees(requested_angle_change)) * move_dist
    y_dist = math.cos(math.degrees(requested_angle_change)) * move_dist

    # Find the smallest and largest distance
    if x_dist < y_dist:
        smaller_dist = x_dist
        longer_dist = y_dist
    else:
        smaller_dist = y_dist
        longer_dist = x_dist

    # Calculate the distance the agent will be travelling
    circle_dist = (2 * math.pi * turn_radius) * (requested_angle_change / 360)
    total_dist = circle_dist + (longer_dist - smaller_dist)

    # Calculate frictional reduction on speed
    deceleration, stopping_distance = calc_friction_effect(agent, env)
    agent.speed_down(deceleration)

    # Increase or decrease the speed of the agent
    if total_dist > current_speed:
        dist_differnece = total_dist - current_speed
        if dist_differnece > agent.max_acceleration:
            acceleration = agent.max_acceleration
        else:
            acceleration = dist_differnece
        agent.speed_up(acceleration)

    elif total_dist < current_speed:
        dist_differnece = current_speed - total_dist
        if current_speed == 0:
            current_speed = 0.00001
        braking = dist_differnece / current_speed
        if braking > agent.max_braking:
            braking = agent.max_braking
        agent.brake(braking)

    # Update the speed and distance possible to travel
    current_speed = agent.current_speed

    # Get new decision if the agent cannot travel the distance
    if current_speed != total_dist:
        total_dist = current_speed

        if total_dist - circle_dist >= 0:
            circle_end = calc_circle_end(
                agent_location, circle_dist, requested_angle_change
            )
            new_move_dist = euclidean_distance(circle_end, decision)

            new_move = calc_move_from_point(decision, circle_end)
            new_angle = calc_move_angle(new_move)
            x_dist = math.sin(math.degrees(new_angle)) * new_move_dist
            y_dist = math.cos(math.degrees(new_angle)) * new_move_dist

            end_point = [circle_end[0] + x_dist, circle_end[1] + y_dist]

            decision = end_point
            agent.set_new_heading(requested_angle_change)

        elif total_dist - circle_dist == 0:
            circle_end = calc_circle_end(
                agent_location, circle_dist, requested_angle_change
            )
            decision = circle_end
            agent.set_new_heading(requested_angle_change)

        elif total_dist - circle_dist < 0:
            circle_dist_factor = total_dist / circle_dist
            angle_change = requested_angle_change * circle_dist_factor
            circle_dist = (2 * math.pi * turn_radius) * (angle_change / 360)

            circle_end = calc_circle_end(agent_location, circle_dist, angle_change)
            decision = circle_end
            agent.set_new_heading(angle_change)

    else:
        # Set new heading - Not correct unsure how to improve
        agent.set_new_heading(requested_angle_change)

    # Get the move from the final decision
    move = calc_move_from_point(decision, agent_location)

    for i in range(4):
        while move[i] > 10:
            move[i] *= 0.75

    move = [int(round(m)) for m in move]

    return move

# original physics function
def calc_step_old(agent, env, decision):
    decision = calc_point_from_move(decision, agent.location)

    agent_location = agent.location

    move_dist = euclidean_distance(agent.location, decision)
    move_route = euclidean_path(agent.location, decision)

    possible_dist = agent.current_speed + agent.max_acceleration

    # Find the reachable point
    if possible_dist < move_dist:
        possible_dist = agent.current_speed + agent.max_acceleration
        for point in move_route:
            if euclidean_distance(agent_location, point) == possible_dist:
                reachable_point = point
                break
    else:
        reachable_point = decision
    reachable_point = decision

    move_dist = euclidean_distance(agent_location, reachable_point)

    # Calculate move
    move = calc_move_from_point(reachable_point, agent_location)

    # Check if the agent must accelerate or brake
    current_speed = agent.current_speed
    deceleration, stopping_distance = calc_friction_effect(agent, env)

    if move_dist < stopping_distance:
        if move_dist > 1:
            agent.speed_down(agent.max_braking)
        if current_speed < 0:
            agent.current_speed = 1

    elif move_dist > stopping_distance:
        if current_speed < agent.top_speed:
            agent.speed_up(agent.max_acceleration)
        if current_speed > agent.top_speed:
            agent.current_speed = agent.max_speed
    
    move_dist = math.ceil(agent.current_speed)

    # Check if the agent can turn the angle it has requested
    current_heading = agent.current_heading
    if current_heading < 0:
        current_heading += 360

    requested_heading = calc_move_angle(move)
    if requested_heading < 0:
        requested_heading += 360

    max_steering_angle = agent.max_steering_angle
    requested_angle_change = abs(requested_heading - current_heading)

    if requested_angle_change > max_steering_angle:
        actual_angle = max_steering_angle

        # Calculate new reachable point
        x_change = math.cos(math.degrees(actual_angle)) * move_dist
        y_change = math.sin(math.degrees(actual_angle)) * move_dist

        if current_heading > 180:
            x_change = -x_change
        if current_heading < 90 or current_heading > 270:
            y_change = -y_change

        reachable_point = [reachable_point[0] + x_change, reachable_point[1] + y_change] 


    # Get the move for reachable point
    move = calc_move_from_point(reachable_point, agent_location)

    return move


def calc_move_angle(move):
    x_dist = abs(move[0] - move[1])
    if x_dist == 0:
        x_dist = 0.00001
    y_dist = abs(move[2] - move[3])

    angle = math.degrees(math.atan(y_dist / x_dist))

    angle_changed = False
    if move[0] < move[1]:
        new_angle = 360 - angle
        angle_changed = True
    if move[2] < move[3]:
        if angle_changed:
            new_angle = 180 + angle
            angle_changed = True
        else:
            new_angle = 180 - angle
            angle_changed = True

    if not angle_changed:
        new_angle = angle

    return new_angle


def calc_fuel_mass(agent):
    if agent.fuel_type == "petrol":
        fuel_density = 0.749
    elif agent.fuel_type == "diesel":
        fuel_density = 0.851

    volume = agent.fuel_tank_volume

    return volume * fuel_density


def calc_weight(mass):
    return mass * gravity


def calc_momentum(mass, velocity):
    return mass * velocity


def calc_friction_effect(agent, env):
    location = agent.location
    grip = agent.grip_strength
    velocity = agent.current_speed
    mass = agent.mass + calc_fuel_mass(agent)
    COF = env.get_friction_coefficient(location)
    momentum = calc_momentum(mass, velocity)

    # Calculate the force due to friction
    force_due_to_friction = (grip * COF) * calc_weight(mass)
    if force_due_to_friction <= 0:
        force_due_to_friction = 0.00001

    # Calculate the acceleration due to friction
    acceleration_due_to_friction = force_due_to_friction / mass

    # Calculate stopping distance considering weight and momentum
    stopping_distance = (momentum**2) / (2 * force_due_to_friction)

    return acceleration_due_to_friction, stopping_distance


def calc_move_from_point(point, agent_location):
    if point[0] < agent_location[0]:
        move_l = abs(point[0] - agent_location[0])
        move_r = 0
    else:
        move_l = 0
        move_r = abs(point[0] - agent_location[0])

    if point[1] < agent_location[1]:
        move_u = abs(point[1] - agent_location[1])
        move_d = 0
    else:
        move_u = 0
        move_d = abs(point[1] - agent_location[1])

    return [move_l, move_r, move_u, move_d]


def calc_point_from_move(move, agent_location):
    new_x = agent_location[0] + move[1] - move[0]
    new_y = agent_location[1] + move[3] - move[2]

    return [new_x, new_y]


def calc_turn_radius(agent):
    wheelbase = agent.wheel_base
    steering_angle = agent.max_steering_angle
    return wheelbase / math.tan(steering_angle / 2)


def calc_circle_end(location, circle_dist, angle):
    circle_x_end = location[0] + (circle_dist * math.cos(angle))
    circle_y_end = location[1] + (circle_dist * math.sin(angle))
    circle_end = [circle_x_end, circle_y_end]

    return circle_end
