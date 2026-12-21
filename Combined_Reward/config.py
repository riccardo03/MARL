"""Parameters of the synthetic problem generator (see generator.py)."""

TASKS = 17  # maximum number of tasks of a problem

AGENTS = 5

MODELS = 5

PARAMETERS = 2

# [minimum, maximum]
ACCURACY = [0.5,0.99]

TIME = [1,2]

ENERGY = [0.1,0.29]  # consumption per hour

SOLVING_SKILL_BASELINE = 0.60  # minimum skill of a combination

BETA = 4  # how fast the accuracy saturates with the skill

# random part of accuracy and time; the rest depends on skill and task difficulty
ACC_RANDOM = 0.3

TIME_RANDOM = 0.333
