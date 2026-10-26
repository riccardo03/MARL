import random
from . import config



class Generator():

    def __init__(self, seed):

        self.read_data()
        self.seed = seed
        self.rng = random.Random(self.seed)


    def generate_data(self, num_tasks=None):

        agents = [f'A{i + 1}' for i in range(self.agents)]  # -> [A1,A2,...AN]
        models = [f'M{i + 1}' for i in range(self.models)]  # -> [M1,M2,...Mn]
        if num_tasks is None:
            num_tasks = self.rng.randint(1, self.tasks)

        tasks = [f"T{i + 1}"for i in range(num_tasks)]
        #tasks = [f'T{i + 1}' for i in range(self.tasks)]  # -> [T1,T2,...Tn]

        l_acc = self.accuracy[0]
        u_acc = self.accuracy[1]

        # lower and upper bound for time
        l_time = self.time[0]
        u_time = self.time[1]

        energy_min = self.energy[0]
        energy_max = self.energy[1]

        combinations = [] # store all the possible combinations (Agent,Model,Param)
        skill = {} # store the skill set of each combination (Agent,Model,Param)
        accuracy = {}
        energy_usage = {}
        time_usage = {}
        task_complexity = {}

        for task in tasks :
            task_complexity[task] = self.rng.random()

        t_avg = {task: 0 for task in tasks}
        e_avg = {task: 0 for task in tasks}
        t_count = {task: 0 for task in tasks}
        e_count = {task: 0 for task in tasks}

        for agent in agents :
            for model in models :
                for param in range(self.parameters) :
                    combinations.append((agent,model,param))

                    skill_key = f"{agent},{model},{param}"
                    skill[skill_key] = self.rng.uniform(self.solving_skill_baseline, 1.0)


                    for task in tasks :
                        key = f"{agent},{model},{param},{task}"

                        accuracy[key] = l_acc + (round(self.rng.uniform(l_acc, u_acc), 2) - l_acc) * (self.acc_random) \
                                   + (1 - self.acc_random) * (u_acc - l_acc) * min(
                        (skill[skill_key] * (1 - task_complexity[task]**3)) * self.beta, 1)

                        time_usage[key] = self.rng.randint(l_time, u_time)
                        time_usage[key] = (time_usage[key] - l_time) * (self.time_random) + l_time + (accuracy[key] - l_acc) / (
                                u_acc - l_acc) * \
                                       task_complexity[task] * (u_time - l_time) * skill[skill_key] * (
                                               1 - self.time_random)
                        t_avg[task] += time_usage[key]
                        t_count[task] += 1

                        en_per_hour = energy_min + (accuracy[key] - l_acc) / (u_acc - l_acc) * (energy_max - energy_min)
                        energy_usage[key] = en_per_hour / 3600 * time_usage[key]
                        
                        e_avg[task] += energy_usage[key]
                        e_count[task] += 1

        for task in tasks:
            t_avg[task] /= t_count[task]
            e_avg[task] /= e_count[task]

        # from the index i get the task Ti
        task_map = {i: task for i, task in enumerate(tasks)}

        # set T and E -> sum(avg(per step(accuracy,energy))))
        E = sum(e_avg.values())
        T = sum(t_avg.values())

        data = {
            "E": E,
            "T": T,
            "combinations" : combinations,
            "skill" : skill,
            "task_complexity" : task_complexity,
            "accuracy" : accuracy,
            "energy_usage" : energy_usage,
            "time_usage" : time_usage,
            "task_map" : task_map,
            "max_tasks": self.tasks,
            "time" : self.time,
            "energy":self.energy
        }

        return data

    def read_data(self):
        self.tasks= config.TASKS
        self.agents = config.AGENTS
        self.parameters = config.PARAMETERS
        self.models = config.MODELS
        self.accuracy = config.ACCURACY
        self.time = config.TIME
        self.energy = config.ENERGY
        self.solving_skill_baseline = config.SOLVING_SKILL_BASELINE
        self.beta = config.BETA
        self.acc_random = config.ACC_RANDOM
        self.time_random = config.TIME_RANDOM
        




