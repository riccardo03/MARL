from Delayed_Reward.Pyomo_model import model as md
import pyomo.environ as pyo


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _key(agent, model, param, task):
    return f"{agent},{model},{param},{task}"


def _action_index(combinations, selected):
    """Return the integer action index of (agent, model, parameter)."""
    selected_tuple = tuple(selected)

    for idx, comb in enumerate(combinations):
        if tuple(comb) == selected_tuple:
            return int(idx)

    return -1


def _selected_action_record(
    *,
    data,
    step_index,
    task,
    agent,
    model,
    param,
    estimated_time,
    estimated_energy,
    observed_time=None,
    observed_energy=None,
):
    """Build a JSON-serializable record for a selected Pyomo action."""
    key = _key(agent, model, param, task)

    selected_accuracy = float(data["accuracy"][key])
    action_index = _action_index(data["combinations"], (agent, model, param))

    record = {
        "step_index": int(step_index),
        "task": str(task),
        "action_index": int(action_index),
        "agent": str(agent),
        "model": str(model),
        "configuration": str(param),
        "accuracy": selected_accuracy,
        "estimated_time": float(estimated_time),
        "estimated_energy": float(estimated_energy),
    }

    if observed_time is not None:
        record["observed_time"] = float(observed_time)
    if observed_energy is not None:
        record["observed_energy"] = float(observed_energy)

    return record


# -----------------------------------------------------------------------------
# Data translation
# -----------------------------------------------------------------------------

# this function translate the data into the expected pyomo dictionary
def translate(clean_data):

    agents = sorted(list(set(c[0] for c in clean_data["combinations"])))
    models = sorted(list(set(c[1] for c in clean_data["combinations"])))
    tasks = sorted(list(clean_data["task_map"].values()))

    pyomo_data = {None: {
        "E": {None: clean_data["E"]},
        "T": {None: clean_data["T"]},
        "L": agents,
        "nl": models,
        "sl": {
            agent: sorted(
                list(set(c[1] for c in clean_data["combinations"] if c[0] == agent))
            )
            for agent in agents
        },
        "slk": {
            (agent, model): sorted(
                list(
                    set(
                        c[2]
                        for c in clean_data["combinations"]
                        if c[0] == agent and c[1] == model
                    )
                )
            )
            for agent, model, _ in clean_data["combinations"]
        },
        "wm": tasks,
        "solved_tasks": [],
        "unsolved_tasks": tasks.copy(),
        "task_complexity": clean_data["task_complexity"],
        "t_bar": {},
        "e_bar": {},
        "Am": {
            task: sorted(list(set(c[0] for c in clean_data["combinations"])))
            for task in tasks
        },
        "comb": clean_data["combinations"],
        "al": {
            (comb[0], comb[1], comb[2], task): clean_data["accuracy"][
                _key(comb[0], comb[1], comb[2], task)
            ]
            for comb in clean_data["combinations"]
            for task in tasks
        },
        "tl": {
            (comb[0], comb[1], comb[2], task): clean_data["time_usage"][
                _key(comb[0], comb[1], comb[2], task)
            ]
            for comb in clean_data["combinations"]
            for task in tasks
        },
        "el": {
            (comb[0], comb[1], comb[2], task): clean_data["energy_usage"][
                _key(comb[0], comb[1], comb[2], task)
            ]
            for comb in clean_data["combinations"]
            for task in tasks
        },
    }}

    return pyomo_data


def pyomo_solver(clean_data):

    pyomo_data = translate(clean_data)

    instance = md.model.create_instance(pyomo_data)

    solver = pyo.SolverFactory("appsi_highs")

    solver.solve(instance, tee=False)

    optimal_min_accuracy = pyo.value(instance.z)

    return optimal_min_accuracy


# -----------------------------------------------------------------------------
# Solve once and collect full selected-action information
# -----------------------------------------------------------------------------

# solve the problem and collect the results to be used in the state space
def solve_new_problem(data):

    results_history = {
        "time_usage": [],
        "energy_usage": [],
        "accuracy": 0.0,
        "selected_actions": [],
    }

    try:
        pyomo_data = translate(data)
        instance = md.model.create_instance(pyomo_data)
        solver = pyo.SolverFactory("appsi_highs")
        solver.solve(instance, tee=False)

        selected_accuracies = []

        for step_index, w in enumerate(instance.unsolved_tasks):
            for (l, model, param) in instance.comb:
                val = instance.x[w, (l, model, param)].value

                if val is not None and val >= 0.5:
                    key = _key(l, model, param, w)

                    selected_time = float(pyo.value(instance.tl[(l, model, param), w]))
                    selected_energy = float(pyo.value(instance.el[(l, model, param), w]))
                    selected_accuracy = float(data["accuracy"][key])

                    observed_time = None
                    observed_energy = None
                    if (
                        "observed_time_usage" in data
                        and "observed_energy_usage" in data
                    ):
                        observed_time = float(data["observed_time_usage"][key])
                        observed_energy = float(data["observed_energy_usage"][key])

                    results_history["time_usage"].append(selected_time)
                    results_history["energy_usage"].append(selected_energy)
                    selected_accuracies.append(selected_accuracy)

                    results_history["selected_actions"].append(
                        _selected_action_record(
                            data=data,
                            step_index=step_index,
                            task=w,
                            agent=l,
                            model=model,
                            param=param,
                            estimated_time=selected_time,
                            estimated_energy=selected_energy,
                            observed_time=observed_time,
                            observed_energy=observed_energy,
                        )
                    )

                    break

        # This is intentionally the minimum selected accuracy across all
        # Pyomo-selected task actions, not the last-task accuracy.
        results_history["accuracy"] = (
            min(selected_accuracies)
            if selected_accuracies
            else 0.0
        )

    except Exception as e:
        print(f"Pyomo solve_new_problem failed: {e}")
        results_history["accuracy"] = 0.0

    return results_history


# -----------------------------------------------------------------------------
# Sequential re-optimization for evaluation
# -----------------------------------------------------------------------------

def solve_with_reopt(data, e_noises, t_noises):
    """Sequentially re-optimize while charging realized time and energy.

    For real-data evaluation problems, ``time_usage`` and ``energy_usage``
    contain training-derived estimates, while ``observed_time_usage`` and
    ``observed_energy_usage`` contain exact held-out measurements. In that
    case, Pyomo plans with the estimates and each selected action is charged
    its own exact observed value.

    The returned ``accuracy`` is explicitly the minimum accuracy across all
    Pyomo-selected task actions, not the accuracy of the final task and not the
    last intermediate z value.

    Legacy datasets without observed dictionaries keep the original noise-array
    behavior.
    """

    pyomo_data = translate(data)
    d = pyomo_data[None]

    E_budget = d["E"][None]
    T_budget = d["T"][None]

    use_exact_observations = (
        "observed_time_usage" in data
        and "observed_energy_usage" in data
    )

    results_history = {
        "estimated_time": [],
        "actual_time": [],
        "estimated_energy": [],
        "actual_energy": [],
        "solution": [],
        "selected_accuracies": [],
        "selected_actions": [],
    }

    noise_index = 0

    while d["unsolved_tasks"]:
        wm = d["unsolved_tasks"][0]
        d["T"][None] = T_budget
        d["E"][None] = E_budget

        try:
            instance = md.model.create_instance(pyomo_data)
            solver = pyo.SolverFactory("appsi_highs")
            solver.solve(instance, tee=False)
        except Exception as exc:
            print(f"Pyomo solve_with_reopt failed: {exc}")
            return {
                "time_usage": results_history["actual_time"],
                "energy_usage": results_history["actual_energy"],
                "accuracy": 0.0,
                "selected_actions": results_history["selected_actions"],
            }

        selected = None
        for l, model, param in instance.comb:
            value = instance.x[wm, (l, model, param)].value
            if value is not None and value >= 0.5:
                selected = (l, model, param)
                break

        if selected is None:
            return {
                "time_usage": results_history["actual_time"],
                "energy_usage": results_history["actual_energy"],
                "accuracy": 0.0,
                "selected_actions": results_history["selected_actions"],
            }

        l, model, param = selected
        key = _key(l, model, param, wm)

        estimated_time = float(pyo.value(instance.tl[(l, model, param), wm]))
        estimated_energy = float(pyo.value(instance.el[(l, model, param), wm]))
        selected_accuracy = float(data["accuracy"][key])

        if use_exact_observations:
            actual_time = float(data["observed_time_usage"][key])
            actual_energy = float(data["observed_energy_usage"][key])
        else:
            if noise_index >= len(t_noises) or noise_index >= len(e_noises):
                raise IndexError(
                    "Not enough legacy time/energy noise values were supplied "
                    "to solve_with_reopt()."
                )
            actual_time = estimated_time + float(t_noises[noise_index])
            actual_energy = estimated_energy + float(e_noises[noise_index])
            noise_index += 1

        actual_time = max(0.0, actual_time)
        actual_energy = max(0.0, actual_energy)

        step_index = len(results_history["selected_actions"])

        results_history["estimated_time"].append(estimated_time)
        results_history["estimated_energy"].append(estimated_energy)
        results_history["actual_time"].append(actual_time)
        results_history["actual_energy"].append(actual_energy)
        results_history["solution"].append(selected)
        results_history["selected_accuracies"].append(selected_accuracy)

        results_history["selected_actions"].append(
            _selected_action_record(
                data=data,
                step_index=step_index,
                task=wm,
                agent=l,
                model=model,
                param=param,
                estimated_time=estimated_time,
                estimated_energy=estimated_energy,
                observed_time=actual_time,
                observed_energy=actual_energy,
            )
        )

        T_budget -= actual_time
        E_budget -= actual_energy

        d["solved_tasks"].append(wm)
        d["unsolved_tasks"].remove(wm)
        d["t_bar"][wm] = actual_time
        d["e_bar"][wm] = actual_energy

    final_accuracy = (
        min(results_history["selected_accuracies"])
        if results_history["selected_accuracies"]
        else 0.0
    )

    return {
        "time_usage": results_history["actual_time"],
        "energy_usage": results_history["actual_energy"],
        "accuracy": final_accuracy,
        "selected_actions": results_history["selected_actions"],
        "estimated_time": results_history["estimated_time"],
        "estimated_energy": results_history["estimated_energy"],
        "solution": results_history["solution"],
        "selected_accuracies": results_history["selected_accuracies"],
    }
