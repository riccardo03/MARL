import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
import glob
import os
from .Pyomo_model import pyomo_solver as solver


def get_latest_experiment_path(base_dir: str) -> str:

    list_of_dirs = glob.glob(os.path.join(base_dir, 'PPO_AgentSelectionEnv_*'))
    if not list_of_dirs:
        return None
    latest_dir = max(list_of_dirs, key=os.path.getctime)
    return latest_dir
def get_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return df[col]

    raise KeyError(
        f"None of these columns exist: {candidates}\n"
        f"Available columns:\n{list(df.columns)}"
    )



def analisys():
  #script_dir = os.path.dirname(__file__)
  #base_output_dir = os.path.join(script_dir, 'OUTPUT')
  #latest_experiment_path = get_latest_experiment_path(base_output_dir)
  project_root = os.getcwd()
  base_output_dir = os.path.join(project_root, 'OUTPUT', __package__)
  latest_experiment_path = get_latest_experiment_path(base_output_dir)

  if not latest_experiment_path:
    print(f"NO EXP FOUND: {base_output_dir}")
    exit()


  progress_file_path = os.path.join(latest_experiment_path, 'progress.csv')
  evaluations_file_path = os.path.join(latest_experiment_path, 'evaluations.json')
  result_file_path = os.path.join(latest_experiment_path, 'result.json')

  try:
    df_progress = pd.read_csv(progress_file_path)
    with open(evaluations_file_path, 'r') as f:
          eval_data = json.load(f)
    with open(result_file_path, 'r') as f:

          last_line = f.readlines()[-1]
          result_json = json.loads(last_line)

  except FileNotFoundError as e:
      print(f" NO FILE FOUND: {e}")
      exit()
  except (json.JSONDecodeError, IndexError) as e:
      print(f"PROBLEM WITH JSON {e}")
      exit()

  try:

      violations = eval_data['evaluations'][-1]['custom_metrics']['violation']
      violation_rate = np.mean(violations)


  except (KeyError, IndexError) as e:
      print(f"ERROR IN VALIDATION DATA: {e}")
      violation_rate = None


  iterations = df_progress['training_iteration']
  
  #train_reward = df_progress['env_runners/episode_return_mean']

  #eval_reward = df_progress['evaluation/env_runners/episode_return_mean']
  train_reward = get_column(
    df_progress,
    [
        "env_runners/episode_return_mean",
        "episode_reward_mean",
        "sampler_results/episode_reward_mean",
    ],)

  eval_reward = get_column(
    df_progress,
    [
        "evaluation/env_runners/episode_return_mean",
        "evaluation/episode_reward_mean",
        "evaluation/sampler_results/episode_reward_mean",
    ],)
  try:
      final_accuracies = eval_data['evaluations'][-1]['custom_metrics']['final_min_accuracy']
      final_accuracies_with_violations = final_accuracies


  except (KeyError, IndexError) as e:
      print(f"ERROR IN VALIDATION DATA: {e}")
      final_accuracies_with_violations = []

  try:
    agent_accuracies = (
        eval_data["evaluations"][-1]
        ["custom_metrics"]["final_min_accuracy"]
    )

    pyomo_accuracies = (
        eval_data["evaluations"][-1]
        ["custom_metrics"]["pyomo_accuracy"]
    )

  except (KeyError, IndexError) as e:
    print(
        f"ERROR IN EVALUATION ACCURACY DATA: {e}"
    )
    agent_accuracies = []
    pyomo_accuracies = []

  
  plt.style.use('seaborn-v0_8-whitegrid')

  fig1, ax1 = plt.subplots(figsize=(14, 7))
  ax1.plot(iterations, train_reward, label='Mean Training Reward', color='dodgerblue', linewidth=2)
  ax1.plot(iterations, eval_reward, label='Mean Evaluation Reward', color='darkorange', linestyle='--',
         linewidth=2)
  ax1.set_title('Reward', fontsize=16)
  ax1.set_xlabel('Training iteration', fontsize=12)
  ax1.set_ylabel('Mean Reward', fontsize=12)
  ax1.legend(fontsize=10)
  ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
  plt.xticks(np.arange(min(iterations), max(iterations) + 1, step=max(1, len(iterations) // 10)))
  plt.tight_layout()
  fig1.savefig(os.path.join(latest_experiment_path,'reward_plot.png'))
  plt.close(fig1)

  if (agent_accuracies and pyomo_accuracies and len(agent_accuracies)== len(pyomo_accuracies)):
      fig2, ax2 = plt.subplots(figsize=(14, 7))

      evaluation_episodes = np.arange(len(agent_accuracies))

      ax2.plot(evaluation_episodes, agent_accuracies, color='lightgreen', marker='o', linestyle='-',
             markersize=5, label='Accuracy for each Episode')

      #ax2.axhline(pyomo_accuracies, color='red', linestyle='-', linewidth=4,
      #          label=f'Accuracy Baseline Pyomo ({PYOMO_BASELINE_ACCURACY:.4f})')
      ax2.plot(evaluation_episodes,pyomo_accuracies,color="red",marker="x",linestyle="--",markersize=5,
            label="Pyomo Accuracy")

      final_accuracies_no_violations = [acc for acc in final_accuracies_with_violations if acc > 0]
      if final_accuracies_no_violations:
          rl_mean_accuracy = np.mean(final_accuracies_no_violations)
          ax2.axhline(rl_mean_accuracy, color='blue', linestyle=':', linewidth=2,
                    label=f'Mean Accuracy (RL Agent) ({rl_mean_accuracy:.4f})')

      ax2.set_title('Evaluation Accuracy', fontsize=16)
      ax2.set_xlabel('Evaluation Episode', fontsize=12)
      ax2.set_ylabel('Final Min Accuracy', fontsize=12)
      ax2.set_ylim(0, 1.05)
      ax2.legend(fontsize=10)
      ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

      plt.tight_layout()
      fig2.savefig(os.path.join(latest_experiment_path,'accuracy_plot.png'))
      plt.close(fig2)

      File_name = os.path.join(latest_experiment_path, f"Violation_Rate.txt")

      with open(File_name, 'w') as f:
          f.write(f"Violation Rate : {violation_rate:.2%}")

  else:
      print("NO ACCURACY AVAILABLE")
