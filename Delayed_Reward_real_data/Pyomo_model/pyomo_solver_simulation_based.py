from Delayed_Reward.Pyomo_model import model as md
import pyomo.environ as pyo


# this function translate the data into the expected pyomo dictionary
def translate(clean_data) :


    agents = sorted(list(set(c[0] for c in clean_data["combinations"])))
    models = sorted(list(set(c[1] for c in clean_data["combinations"])))
    tasks = sorted(list(clean_data['task_map'].values()))

    pyomo_data = {None: {
        'E': {None: clean_data['E']},
        'T': {None: clean_data['T']},
        'L':  agents,
        'nl':  models,
        'sl': {agent: sorted(list(set(c[1] for c in clean_data["combinations"] if c[0] == agent))) for agent in agents},
        'slk': {(agent, model): sorted(
            list(set(c[2] for c in clean_data["combinations"] if c[0] == agent and c[1] == model))) for agent, model, _
                in clean_data["combinations"]},
        'wm':  tasks,
        'solved_tasks': [],
        'unsolved_tasks':  tasks.copy(),
        'task_complexity': clean_data['task_complexity'],
        't_bar': {},
        'e_bar': {},
        'Am': {task: sorted(list(set(c[0] for c in clean_data["combinations"]))) for task in tasks},
        'comb':  clean_data['combinations'],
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

    solver = pyo.SolverFactory('appsi_highs')


    results = solver.solve(instance, tee=False)

    optimal_min_accuracy = pyo.value(instance.z)

    return optimal_min_accuracy

#solve the problem and collect the results to be used in the state space
def solve_new_problem(data):

    results_history = {
        'time_usage': [],
        'energy_usage': [],
        'accuracy': 0
    }
    try :
         pyomo_data = translate(data)
         instance = md.model.create_instance(pyomo_data)
         solver = pyo.SolverFactory('appsi_highs')
         results = solver.solve(instance, tee=False)

         for w in instance.unsolved_tasks:
            for (l, model, param) in instance.comb:
                val = instance.x[w, (l, model, param)].value
                if val is not None and val >= 0.5:
                     results_history['time_usage'].append(instance.tl[(l, model, param), w])
                     results_history['energy_usage'].append(instance.el[(l, model, param), w])

         results_history['accuracy'] = instance.z.value if instance.z.value is not None else 0.0

    except Exception as e:
        print(f"Pyomo solve_new_problem failed: {e}")
        results_history['accuracy'] = 0.0


    return results_history


def solve_with_reopt(data,e_noises,t_noises):

    pyomo_data = translate(data)

    d = pyomo_data[None]
    task_list = list(d["unsolved_tasks"].copy())

    E_budget = d["E"][None]
    T_budget = d["T"][None]


    results_history = {
        'estimated_time': [],  # -> Estimated Time for task i
        'actual_time': [],  # -> Actual Time for task i
        'estimated_energy': [],  # -> Estimated energy for task i
        'actual_energy': [],  # Actual Energy for task i
        'solution': [],  # -> combination of agent, algo, param for task i
        'estimated_solution': [],
        'actual_accuracy': []
    }


    idx =0
    while d['unsolved_tasks']:
        wm = d['unsolved_tasks'][0]

        d["T"][None] = T_budget
        d["E"][None] = E_budget

        try:
            instance = md.model.create_instance(pyomo_data)
            solver = pyo.SolverFactory('appsi_highs')
            results = solver.solve(instance, tee=False)


        except Exception as e:

            results_history = {
                'time_usage': [],
                'energy_usage': [],
                'accuracy': 0
            }
            return results_history

        for (l, model, param) in instance.comb:
            val = instance.x[wm, (l, model, param)].value
            if val is not None and val >= 0.5:
                t = instance.tl[(l, model, param), wm]
                e = instance.el[(l, model, param), wm]

                t_noise = t_noises[idx]
                e_noise = e_noises[idx]

                actual_time = t + t_noise
                actual_energy = e + e_noise

                idx +=1

                results_history['actual_time'].append(actual_time)
                results_history['actual_energy'].append(actual_energy)

                T_budget -= actual_time
                E_budget -= actual_energy

                results_history['solution'].append((l, model, param))

        results_history['actual_accuracy'].append(instance.z.value)

        d['solved_tasks'].append(wm)
        d['unsolved_tasks'].remove(wm)


        d['t_bar'][wm] = actual_time
        d['e_bar'][wm] = actual_energy

    final_accuracy = min(results_history['actual_accuracy'])


    pyomo_results = {
        'time_usage': results_history['actual_time'],
        'energy_usage': results_history['actual_energy'],
        'accuracy': final_accuracy
    }
    return pyomo_results





