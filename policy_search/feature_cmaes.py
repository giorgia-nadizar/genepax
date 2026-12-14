"""Nested reward search: CGP features outside, CMA-ES linear readout inside."""

from functools import partial
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from qdax.baselines.cmaes import CMAES
from qdax.core.containers.ga_repertoire import GARepertoire

from distillation.fit_feature_imitation import feature_policy_action
from distillation.rollouts import sanitize_action
from genepax.evolution.custom_emitters import CustomMixingEmitter
from genepax.evolution.evolution_metrics import custom_ga_metrics
from genepax.evolution.genetic_algorithm_extra_scores import GeneticAlgorithmWithExtraScores
from genepax.evolution.tournament_selector import TournamentSelector


def _positive_count(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def evaluate_readout_policy(genotype, cgp, environment, episode_keys, *, steps, fixed_horizon=False):
    """Return each episode's reward, including its first terminal transition."""
    def episode(key):
        state = environment.reset(key)

        def condition(carry):
            _, step, _, done = carry
            return (step < steps) & ~done

        def step_fn(carry):
            state, step, reward, _ = carry
            action = sanitize_action(feature_policy_action(genotype, cgp, state.obs))
            state = environment.step(state, action)
            return state, step + 1, reward + state.reward, state.done.astype(bool)

        if fixed_horizon:
            def scan_step(carry, _):
                state, total, done = carry
                action = sanitize_action(feature_policy_action(genotype, cgp, state.obs))
                state = environment.step(state, action)
                total = total + jnp.where(done, 0., state.reward)
                return (state, total, done | state.done.astype(bool)), None
            (_, reward, _), _ = jax.lax.scan(
                scan_step, (state, jnp.zeros_like(state.reward), jnp.asarray(False)),
                xs=None, length=steps)
            return reward

        # Under vmap, JAX masks finished lanes and stops when all lanes finish.
        # Include the terminal reward, without stepping to the fixed horizon.
        _, _, reward, _ = jax.lax.while_loop(
            condition, step_fn, (state, jnp.asarray(0), jnp.zeros_like(state.reward),
                                 jnp.asarray(False)))
        return reward

    return jax.vmap(episode)(episode_keys)


def make_readout_optimizer(cgp, environment, *, n_rounds=10, population_size=None,
                           sigma=0.5, episodes=10, steps=1000, evaluation_seed=0,
                           fixed_horizon=False):
    """Build a JIT-compatible optimizer for one fixed graph.

    CMA-ES optimizes all (k + 1) * action_size coefficients jointly, including
    the final intercept row, using mean episodic reward (maximization). Each
    graph starts from zero mean and identity covariance, regardless of inherited
    readout weights. Exactly n_rounds populations are evaluated; the best sampled
    readout over ALL rounds is retained, not the unevaluated final CMA mean.

    Reset keys are fixed across candidates, rounds and outer generations. These
    are search returns, not held-out evaluation. Invalid coefficients or any
    nonfinite episode return make a candidate invalid (-inf fitness). If no
    valid candidate is found the graph receives -inf and zero coefficients.
    """
    for name, value in [('n_rounds', n_rounds), ('episodes', episodes), ('steps', steps)]:
        _positive_count(name, value)
    dimension = cgp.n_custom_weights
    if (cgp.n_inputs != environment.observation_size or
            dimension != (cgp.n_outputs + 1) * environment.action_size):
        raise ValueError('CGP dimensions must match environment observations and linear readout')
    if cgp.weights_mutation:
        raise ValueError('Disable CGP weights_mutation; CMA-ES owns the readout coefficients')
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive')
    if population_size is None:
        population_size = 4 + int(3 * math.log(dimension))
    _positive_count('population_size', population_size, minimum=4)
    num_best = population_size // 2
    optimizer = CMAES(population_size=population_size, search_dim=dimension,
                      fitness_function=lambda _: jnp.asarray(0.), num_best=num_best,
                      init_sigma=sigma, mean_init=jnp.zeros(dimension))
    episode_keys = jax.random.split(jax.random.key(evaluation_seed), episodes)

    def optimize(genotype, key, initial_coefficients=None, coordinate_scales=None):
        warm_start = initial_coefficients is not None
        center = jnp.zeros(dimension) if initial_coefficients is None else initial_coefficients
        scales = jnp.ones(dimension) if coordinate_scales is None else coordinate_scales
        def evaluate(coordinates):
            coefficients = center + scales * coordinates
            policy = cgp.update_weights(genotype, {'custom_weights': coefficients})
            returns = evaluate_readout_policy(policy, cgp, environment, episode_keys, steps=steps,
                                              fixed_horizon=fixed_horizon)
            reward = jnp.mean(returns)
            valid = (jnp.all(jnp.isfinite(coefficients)) &
                     jnp.all(jnp.isfinite(returns)) & jnp.isfinite(reward))
            return jnp.where(valid, reward, -jnp.inf)

        def round_step(carry, _):
            state, key, best_weights, best_reward = carry
            key, sample_key = jax.random.split(key)
            samples = optimizer.sample(state, sample_key)
            rewards = jax.vmap(evaluate)(samples)
            order = jnp.argsort(-rewards, stable=True)
            winner = order[0]
            improved = rewards[winner] > best_reward
            best_weights = jnp.where(improved, samples[winner], best_weights)
            best_reward = jnp.maximum(best_reward, rewards[winner])
            # Invalid vectors must never contaminate covariance adaptation.
            ranked = samples[order[:num_best]]
            ranked = jnp.where(jnp.isfinite(rewards[order[:num_best]])[:, None],
                               ranked, samples[winner])
            state = jax.lax.cond(jnp.isfinite(rewards[winner]),
                                 lambda s: optimizer.update_state(s, ranked),
                                 lambda s: s, state)
            return (state, key, best_weights, best_reward), best_reward

        baseline_reward = evaluate(jnp.zeros(dimension)) if warm_start else jnp.asarray(-jnp.inf)
        (_, _, coefficients, reward), history = jax.lax.scan(
            round_step, (optimizer.init(), key, jnp.zeros(dimension), baseline_reward),
            xs=None, length=n_rounds,
        )
        policy = cgp.update_weights(genotype, {'custom_weights': center + scales * coefficients})
        return policy, reward, history

    return jax.jit(optimize)


def search_feature_cmaes(cgp, environment, *, seed=0, n_gens=100, n_pop=100,
                         n_rounds=10, cma_population_size=None, sigma=0.5,
                         episodes=10, steps=1000, evaluation_seed=0,
                         graph_batch_size=4, generation_callback=None, fixed_horizon=False, total_cma_rounds=None):
    """Evolve feature graphs using their CMA-optimized rollout reward as fitness.

    n_gens includes evaluation of the initial population. Every new graph gets
    n_rounds of fresh CMA-ES optimization; elites retain their scored readouts.
    Outer mutation touches graph genes only. No expert data, least-squares fit,
    or imitation objective is used: the readout is linear, reward-optimized.
    Total episode budget is n_gens * n_pop * n_rounds * CMA population * episodes.
    All work uses JAX's selected device; this function does not launch processes.
    """
    _positive_count('n_gens', n_gens)
    _positive_count('n_pop', n_pop, minimum=2)
    _positive_count('graph_batch_size', graph_batch_size)
    graph_count = n_gens * n_pop
    if total_cma_rounds is None: total_cma_rounds = graph_count * n_rounds
    _positive_count('total_cma_rounds', total_cma_rounds)
    if not graph_count <= total_cma_rounds <= graph_count * n_rounds:
        raise ValueError('Total CMA rounds must give every graph between 1 and n_rounds rounds')
    rounds_per_graph = np.full(graph_count, total_cma_rounds // graph_count, dtype=np.int32)
    rounds_per_graph[:total_cma_rounds % graph_count] += 1
    # Group equal round counts before vmap: a batched conditional would still
    # execute inactive lanes and silently exceed the simulator-step budget.
    optimize_batches = {
        int(count): jax.jit(jax.vmap(make_readout_optimizer(
            cgp, environment, n_rounds=int(count), population_size=cma_population_size,
            sigma=sigma, episodes=episodes, steps=steps, evaluation_seed=evaluation_seed,
            fixed_horizon=fixed_horizon)))
        for count in np.unique(rounds_per_graph)
    }
    scored_populations = 0

    def score_population(genotypes, key):
        nonlocal scored_populations
        scored_populations += 1
        keys = jax.random.split(key, n_pop)
        batches = []
        start = 0
        local_rounds = rounds_per_graph[(scored_populations-1)*n_pop:scored_populations*n_pop]
        while start < n_pop:
            count = int(local_rounds[start])
            end = start + 1
            while end < min(start + graph_batch_size, n_pop) and local_rounds[end] == count:
                end += 1
            started = time.perf_counter()
            print(f'Population {scored_populations}: evaluating graphs {start + 1}-{end}/{n_pop}',
                  flush=True)
            policies, rewards, _ = optimize_batches[count](
                jax.tree.map(lambda x: x[start:end], genotypes), keys[start:end])
            jax.block_until_ready(rewards)
            batches.append((policies, rewards))
            print(f'Population {scored_populations}: graphs {end}/{n_pop} complete '
                  f'in {time.perf_counter() - started:.2f}s (includes compilation on first call)',
                  flush=True)
            start = end
        policies, rewards = jax.tree.map(lambda *xs: jnp.concatenate(xs), *batches)
        return rewards[:, None], {'updated_params': policies, 'reward': rewards}

    emitter = CustomMixingEmitter(
        mutation_fn=jax.jit(jax.vmap(cgp.mutate)), variation_fn=None,
        variation_percentage=0, batch_size=n_pop,
        selector=TournamentSelector(tournament_size=min(3, n_pop)),
    )
    ga = GeneticAlgorithmWithExtraScores(
        scoring_function=score_population, emitter=emitter,
        metrics_function=partial(custom_ga_metrics, extra_scores_metrics={'reward': jnp.ravel}),
        lamarckian=True,
    )
    key, init_key, ga_key = jax.random.split(jax.random.key(seed), 3)
    initial = jax.jit(jax.vmap(cgp.init))(jax.random.split(init_key, n_pop))
    repertoire, state, _ = ga.init(initial, n_pop, ga_key)
    history = []
    for generation in range(n_gens):
        if generation:
            key, update_key = jax.random.split(key)
            repertoire, state, _ = ga.update(repertoire, state, update_key)
        rewards = np.asarray(repertoire.fitnesses[:, 0])
        if not np.isfinite(rewards).any():
            raise FloatingPointError('No graph produced a finite rollout reward')
        cma_size = cma_population_size or 4 + int(3 * math.log(cgp.n_custom_weights))
        spent_steps = int(rounds_per_graph[:(generation+1)*n_pop].sum()) * cma_size * episodes * steps
        history.append(dict(generation=generation, search_timesteps=spent_steps, best_reward=float(rewards.max()),
                            median_reward=float(np.median(rewards))))
        print(f'Generation {generation + 1}/{n_gens}: '
              f'best_reward={history[-1]["best_reward"]:.6f}, '
              f'median_reward={history[-1]["median_reward"]:.6f}', flush=True)
        if generation_callback is not None:
            generation_callback(repertoire, history)
    best = int(np.argmax(rewards))
    cma_size = cma_population_size or 4 + int(3 * math.log(cgp.n_custom_weights))
    return dict(
        genotype=jax.tree.map(lambda x: x[best], repertoire.genotypes),
        repertoire=GARepertoire.init(genotypes=repertoire.genotypes,
                                     fitnesses=repertoire.fitnesses, population_size=n_pop),
        reward=float(rewards[best]), history=history,
        config=dict(seed=seed, n_gens=n_gens, n_pop=n_pop, n_rounds=n_rounds,
                    cma_population_size=cma_size, sigma=sigma, episodes=episodes,
                    steps=steps, evaluation_seed=evaluation_seed,
                    graph_batch_size=graph_batch_size, fixed_horizon=fixed_horizon,
                    readout_initialization='zero_mean_fresh_cma_per_graph',
                    fitness='best_sampled_mean_search_return',
                    total_cma_rounds=total_cma_rounds,
                    episode_evaluations=total_cma_rounds * cma_size * episodes),
    )
