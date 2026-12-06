import time
import physics
from tqdm import tqdm
from environment import *
from genetics import *
from utils import load_yml


def main(config_path="config.yml"):
    config = load_yml(config_path)

    # Set up variables
    main_start_time = time.time()
    generations_results = []
    stored_generation_envs = []
    best_agent = None

    # Load config variables
    use_NN = config["use_NN"]
    use_physics = config["use_physics"]
    old_physics = config["old_physics"]
    show_graphs = config["show_graphs"]
    show_best_per_gen = config["show_best_per_gen"]
    show_overall_best = config["show_overall_best"]
    show_env = config["show_env"]

    # Loop through number of generations
    population = generate_population(config["pop_size"], config)
    for generation in range(config["num_gens"]):

        print("\n <<< GENERATION " + str(generation) + " >>> ")
        start_time = time.time()

        # Generate track
        env = Track(config["filepath"])

        # If it is the first generations make an initial population, else create a new generation
        if generation > 0:
            population = new_generation(population, 
                                        config["keep_percentage"], 
                                        config['crossover_rate'], 
                                        config['mutation_intensity'], 
                                        config['mutation_rate'])

        # Pick a start point on the start line.
        for new_agent in population:
            new_agent.update_coordinates(env.pick_start())

        iters = 0
        # Update agent positions until all cars have crashed or finished.
        with tqdm(total=config["max_iters"]) as pbar:
            while True:
                pbar.update(1)

                all_crashed = False
                reached_iters = False

                for agent in population:
                    # Only updates positions of cars that have not crashed and have not finished.
                    if not agent.has_crashed and not agent.is_finished:
                        # Make a decision; calculate final resting place; update location.
                        if use_NN:
                            decision = agent.make_decision(env)
                        else:
                            decision = agent.make_decision_old(env, iters)

                        if use_physics:
                            if old_physics:
                                corrected_move = physics.calc_step_old(agent, env, decision)
                            else:
                                corrected_move = physics.calc_step(agent, env, decision)
                        else:
                            corrected_move = decision
                        
                        agent.update(corrected_move)

                        # Agent crashed if: move is out of bounds, or they have run out of fuel,
                        is_valid = env.is_location_valid(agent.location)
                        if not is_valid:
                            agent.has_crashed = True
                            del agent.prev_location[-1]
                        elif agent.fuel_tank_volume <= 0:
                            agent.has_crashed = True

                        # If the move is valid, check if they have crossed a checkpoint.
                        if is_valid:
                            for cp_idx, checkpoint in enumerate(env.checkpoints):
                                if check_checkpoint_passed(agent, checkpoint):
                                    agent.checkpoints_passed.append(cp_idx + 1)

                            # Adjust the fitness of agents depending on number of checkpoints crossed.
                            agent.fitness = 0
                            if len(agent.checkpoints_passed) > 0:
                                agent.fitness = sum(
                                    env.checkpoint_distances[
                                        : np.max(agent.checkpoints_passed)
                                    ]
                                ) + np.linalg.norm(
                                    agent.location
                                    - np.mean(
                                        env.checkpoints[
                                            np.max(agent.checkpoints_passed)
                                        ],
                                        0,
                                    )
                                )

                            if len(np.unique(agent.checkpoints_passed)) == len(
                                env.checkpoints
                            ):
                                agent.is_finished = True

                # If all agents crashed then break
                if all([(agent.has_crashed or agent.is_finished) for agent in population]):
                    all_crashed = True
                    break

                # Break if iterations exceed set limit
                iters += 1
                if iters >= config["max_iters"]:
                    reached_iters = True
                    break

        if all_crashed:
            print("\nAll agents have crashed. Ending generation.")
        elif reached_iters:
            print("\nReached maximum iterations. Ending generation.")

        # Plot the route of each agent on the track.
        for idx, agent in enumerate(population):
            env.plot_route(agent.prev_location, 50 + (idx * 5))

        # Plot the checkpoints on the track.
        for checkpoint in env.checkpoints:
            env.plot_lines(checkpoint, idx + 1)

        # Get Output Per Generation
        highest_fitness_data = [0, None]
        highest_fitness = max([a.fitness for a in population])
        for agent in population:
            if agent.fitness == highest_fitness:
                highest_fitness_data = [agent.fitness, agent]
                break

        finished_agents = [a for a in population if a.is_finished]

        avg_fitness = np.mean([a.fitness for a in population])

        print(f"Highest fitness in generation = {str(highest_fitness)}")
        print(f"Average fitness in generation = {str(avg_fitness)}")
        print(f"Number of agents that finished = {str(len(finished_agents))}")
        print(f"Time taken = {time.time() - start_time:.2f} seconds")

        if show_best_per_gen:
            print("\nBest agent in generation:")
            print(highest_fitness_data[1].__str__())

        if best_agent is None or highest_fitness_data[0] > best_agent.fitness:
            best_agent = highest_fitness_data[1]

        generations_results.append([generation, highest_fitness, avg_fitness, len(finished_agents)])

        # Display the track.
        stored_generation_envs.append(env)
        if show_env:
            env.show()

    # Get output
    print("\n <<< FINISHED >>> ")
    print("Highest overall fitness = " + str(max([a[1] for a in generations_results])))
    print("Best Average fitness = " + str(max([a[2] for a in generations_results])))
    print("Total time taken = {:.2f} seconds".format(time.time() - main_start_time))

    if show_overall_best:
        print("\nBest agent overall:")
        print(best_agent.__str__())

    # Plot results from all generations.
    if show_graphs:
        show_results(generations_results)

    print("\n <<< END >>> \n")

    # Used as a breakpoint to access variables.
    end = True


if __name__ == "__main__":
    main()
