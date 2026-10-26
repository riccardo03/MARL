import pyomo.environ as pyo


model = pyo.AbstractModel()


model.E = pyo.Param() # -> TOTAL ENERGY BUDGET
model.T = pyo.Param() # -> TOTAL TIME BUDGET

#AGENTS SET

#set of Agents
model.L = pyo.Set()

#set of Algorithms
model.nl = pyo.Set()

# each agent l has some algorithms     ||||    sl[Agent l] = (set of algorithms)
model.sl = pyo.Set(model.L,within=model.nl)

# each couple (agent l, algo k) has some parameters |||| slk[Agent l, Algo k] = (set of param)
model.slk = pyo.Set(model.L, model.nl)

#PROMPT PLAN

#set of tasks
model.wm = pyo.Set()

#set of tasks solved
model.solved_tasks = pyo.Set(within=model.wm)

#set of tasks to solve
model.unsolved_tasks = pyo.Set(within=model.wm)

# each task has a level of complexity
model.task_complexity = pyo.Param(model.wm,within = pyo.NonNegativeReals)

# actual time used
model.t_bar = pyo.Param(model.solved_tasks)

# actual energy used
model.e_bar = pyo.Param(model.solved_tasks)



#set of agents capable of solving task wm      ||||   Am[Task wm] = (set of agents)
model.Am = pyo.Set(model.wm,within=model.L)


# AGENTS PARAMETERS
#create a tuple (agent l, algo k, param z)
def slk_index(model) :
    for l in model.L :
        for algo in model.sl[l] :
            for param in model.slk[l,algo] :
                yield (l,algo,param)

#crete a set (agent l, algo k, param z)
model.comb = pyo.Set(dimen=3,initialize=slk_index)

#expected accuracy of Agent l on task m, with algo s with param k
model.al = pyo.Param(model.comb,model.wm,within=pyo.UnitInterval)

#expected exec. time of Agent l on task m, with algo s with param k
model.tl = pyo.Param(model.comb,model.wm,within=pyo.NonNegativeReals)

#expected energy consumption of Agent l on task m, with algo s with param k
model.el = pyo.Param(model.comb,model.wm,within=pyo.NonNegativeReals)

#DECISION VECTOR
# x = 1 if agent l with algo s, with param k on task m is selected, 0 otherwise
model.x = pyo.Var(model.wm,model.comb,within = pyo.Binary)

#minimum accuracy
model.z = pyo.Var()

#CONSTRAINTS
def one_agent_per_task(model,wm):
    return sum(model.x[wm,(l,algo,param)] for (l,algo,param) in model.comb if l in model.Am[wm]) == 1

model.one_agent_per_task = pyo.Constraint(model.unsolved_tasks,rule=one_agent_per_task)

def time_budget_constraint(model):
    return sum(model.x[wm,(l,algo,param)] * model.tl[(l,algo,param),wm]
               for wm in model.unsolved_tasks
               for (l,algo,param) in model.comb if l in model.Am[wm]) <= model.T

model.time_budget = pyo.Constraint(rule = time_budget_constraint)

def energy_budget_constraint(model):
    return sum(model.x[wm,(l,algo,param)] * model.el[(l,algo,param),wm]
               for wm in model.unsolved_tasks
               for (l,algo,param) in model.comb if l in model.Am[wm]) <= model.E

model.energy_budget = pyo.Constraint(rule = energy_budget_constraint)

def min_accuracy(model,wm):
    return sum(model.x[wm,(l,algo,param)]*model.al[(l,algo,param),wm]
               for (l,algo,param) in model.comb if l in model.Am[wm]) >= model.z

model.min_accuracy = pyo.Constraint(model.unsolved_tasks,rule = min_accuracy)


def avg_per_step_accuracy(model):
    return sum(model.x[wm,(l,algo,param)] * model.al[(l,algo,param),wm]
               for wm in model.unsolved_tasks
               for (l,algo,param) in model.comb if l in model.Am[wm])

#model.objective = pyo.Objective(rule=avg_per_step_accuracy,sense=pyo.maximize)

#OBJECTIVE
model.objective = pyo.Objective(expr=model.z,sense = pyo.maximize)