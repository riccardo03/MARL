from . import model as md
import pyomo.environ as pyo

TIME_LIMIT = 10
def get_solver():
    solver = pyo.SolverFactory("appsi_highs")
    solver.options["time_limit"] = TIME_LIMIT
    solver.options["threads"] = 1
    return solver
# this function translate the data into the expected pyomo dictionary
def translate(clean_data) :


    agents = sorted(list(set(c[0] for c in clean_data["combinations"])))
    models = sorted(list(set(c[1] for c in clean_data["combinations"])))
    #tasks = sorted(list(clean_data['task_map'].values()))
    tasks = list(clean_data["task_map"].values())

    pyomo_data = {None: {
        'E': {None: clean_data['E']},
        'T': {None: clean_data['T']},
        'L': {None: agents},
        'nl': {None: models},
        'sl': {agent: sorted(list(set(c[1] for c in clean_data["combinations"] if c[0] == agent))) for agent in agents},
        'slk': {(agent, model): sorted(
            list(set(c[2] for c in clean_data["combinations"] if c[0] == agent and c[1] == model))) for agent, model, _
                in clean_data["combinations"]},
        'wm': {None: tasks.copy()},
        'solved_tasks': {None: []},
        'unsolved_tasks': {None: tasks.copy()},
        'task_complexity': clean_data['task_complexity'],
        't_bar': {},
        'e_bar': {},
        'Am': {task: sorted(list(set(c[0] for c in clean_data["combinations"]))) for task in tasks},
        'comb': {None: clean_data['combinations']},
        'al': {(comb[0], comb[1], comb[2], task): clean_data['accuracy'][f"{comb[0]},{comb[1]},{comb[2]},{task}"] for
               comb in clean_data["combinations"] for task in tasks},
        'tl': {(comb[0], comb[1], comb[2], task): clean_data['time_usage'][f"{comb[0]},{comb[1]},{comb[2]},{task}"] for
               comb in clean_data["combinations"] for task in tasks},
        'el': {(comb[0], comb[1], comb[2], task): clean_data['energy_usage'][f"{comb[0]},{comb[1]},{comb[2]},{task}"]
               for comb in clean_data["combinations"] for task in tasks}
    }}
    return pyomo_data

def pyomo_solver(clean_data) :

    pyomo_data = translate(clean_data)

    instance = md.model.create_instance(pyomo_data)

    #solver = pyo.SolverFactory('appsi_highs')
    #solver.options["time_limit"] = TIME_LIMIT
    #solver.options["threads"] = 1
    solver = get_solver()

    results = solver.solve(instance, tee=False)

    optimal_min_accuracy = pyo.value(instance.z)

    return optimal_min_accuracy

def solve_new_problem(data):

    results_history = {
        "time_usage": [],
        "energy_usage": [],
        "accuracy": 0.0,
    }

    try:
        pyomo_data = translate(data)

        instance = md.model.create_instance(
            pyomo_data
        )

        solver = get_solver()
        solver.solve(instance, tee=False)

        # Preserve actual task order.
        for w in data["task_map"].values():

            selected = False

            for (l, model, param) in instance.comb:

                val = pyo.value(
                    instance.x[
                        w,
                        (l, model, param)
                    ]
                )

                if val is not None and val >= 0.5:

                    results_history[
                        "time_usage"
                    ].append(
                        float(
                            pyo.value(
                                instance.tl[
                                    (l, model, param),
                                    w
                                ]
                            )
                        )
                    )

                    results_history[
                        "energy_usage"
                    ].append(
                        float(
                            pyo.value(
                                instance.el[
                                    (l, model, param),
                                    w
                                ]
                            )
                        )
                    )

                    selected = True
                    break

            if not selected:
                raise RuntimeError(
                    f"No Pyomo assignment found for task {w}"
                )

        results_history["accuracy"] = float(
            pyo.value(instance.z)
        )

    except Exception as e:
        raise RuntimeError(
            f"Pyomo solve_new_problem failed: {e}"
        ) from e

    return results_history


def solve_with_reopt(clean_data, noised_data, margin=0.0):

    pyomo_data = translate(clean_data)
    d = pyomo_data[None]

    E_budget = clean_data["E"]
    T_budget = clean_data["T"]

    E_plan = (1 - margin) * clean_data["E"]
    T_plan = (1 - margin) * clean_data["T"]

    results_history = {
        "actual_time": [],
        "actual_energy": [],
        "solution": [],
        "actual_accuracy": [],
    }

    while d["unsolved_tasks"][None]:

        wm = d["unsolved_tasks"][None][0]

        # Current remaining budgets.
        d["T"][None] = T_plan
        d["E"][None] = E_plan

        try:
            instance = md.model.create_instance(
                pyomo_data
            )

            solver = get_solver()
            solver.solve(instance, tee=False)

        except Exception as e:
            print(
                f"Pyomo reoptimization failed "
                f"for task {wm}: {e}"
            )

            return {
                "time_usage": results_history[
                    "actual_time"
                ],
                "energy_usage": results_history[
                    "actual_energy"
                ],
                "accuracy": 0.0,
                "violation": True,
                "plan_infeasible": True,
            }

        selected = False

        for (l, model, param) in instance.comb:

            val = pyo.value(
                instance.x[
                    wm,
                    (l, model, param)
                ]
            )

            if val is not None and val >= 0.5:

                key = (
                    f"{l},{model},{param},{wm}"
                )

                # Nominal accuracy of the choice
                # actually committed now.
                actual_accuracy = float(
                    clean_data["accuracy"][key]
                )

                # Use the noise realization that was
                # already generated for this combination.
                actual_time = float(
                    noised_data["time_usage"][key]
                )

                actual_energy = float(
                    noised_data["energy_usage"][key]
                )

                T_budget -= actual_time
                E_budget -= actual_energy
                T_plan -= actual_time
                E_plan -= actual_energy
                results_history[
                    "actual_time"
                ].append(actual_time)

                results_history[
                    "actual_energy"
                ].append(actual_energy)

                results_history[
                    "actual_accuracy"
                ].append(actual_accuracy)

                results_history[
                    "solution"
                ].append(
                    (l, model, param)
                )

                selected = True
                break

        if not selected:
            return {
                "time_usage": results_history[
                    "actual_time"
                ],
                "energy_usage": results_history[
                    "actual_energy"
                ],
                "accuracy": 0.0,
                "violation": True,
                "plan_infeasible": True,
            }

        # Actual execution violated the budget.
        if T_budget < 0 or E_budget < 0:
            return {
                "time_usage": results_history[
                    "actual_time"
                ],
                "energy_usage": results_history[
                    "actual_energy"
                ],
                "accuracy": 0.0,
                "violation": True,
                "plan_infeasible": False,
            }

        d["solved_tasks"][None].append(wm)
        d["unsolved_tasks"][None].remove(wm)

        d["t_bar"][wm] = actual_time
        d["e_bar"][wm] = actual_energy

    final_accuracy = min(
        results_history["actual_accuracy"]
    )

    return {
        "time_usage": results_history[
            "actual_time"
        ],
        "energy_usage": results_history[
            "actual_energy"
        ],
        "accuracy": final_accuracy,
        "violation": False,
        "plan_infeasible": False,
    }

