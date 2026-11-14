import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
import glob
import os


def get_latest_experiment_path(base_dir: str) -> str:

    list_of_dirs = glob.glob(os.path.join(base_dir, 'PPO_AgentSelectionEnv_*'))
    if not list_of_dirs:
        return None
    latest_dir = max(list_of_dirs, key=os.path.getctime)
    return latest_dir

def analisys(smooth=50) :

  project_root = os.getcwd()
  base_output_dir = os.path.join(project_root, 'OUTPUT', __package__)
  latest_experiment_path = get_latest_experiment_path(base_output_dir)

  if not latest_experiment_path:
    print(f"NO EXP FOUND: {base_output_dir}")
    return


  progress_file_path = os.path.join(latest_experiment_path, 'progress.csv')
  evaluations_file_path = os.path.join(latest_experiment_path, 'evaluations.json')

  try:
    df_progress = pd.read_csv(progress_file_path)
    with open(evaluations_file_path, 'r') as f:
          eval_data = json.load(f)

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

  try:
      agent_accuracies = eval_data['evaluations'][-1]['custom_metrics']['final_min_accuracy']
      pyomo_accuracies = eval_data['evaluations'][-1]['custom_metrics']['pyomo_accuracy']

      episode_violations = eval_data['evaluations'][-1]['custom_metrics']['violation']

      if agent_accuracies and pyomo_accuracies and len(agent_accuracies) == len(pyomo_accuracies) :
          fig2,ax2 = plt.subplots(figsize=(14,7))

          valid_x,valid_y = [],[]
          invalid_x,invalid_y = [],[]

          for i, (acc, viol) in enumerate(zip(agent_accuracies, episode_violations)) :
              if viol > 0:
                  invalid_x.append(i)
                  invalid_y.append(acc)
              else :
                  valid_x.append(i)
                  valid_y.append(acc)

          if valid_x:
             ax2.scatter(valid_x,valid_y,color='lightgreen',marker='o',s=40,label='Valid Solution',zorder=5)

          if invalid_x:
              ax2.scatter(invalid_x,invalid_y,facecolor='none',edgecolors='red',marker='o',s=40,label = 'Violated Constraints',zorder=5)



          evaluation_episodes = np.arange(len(agent_accuracies))

          ax2.plot(evaluation_episodes, pyomo_accuracies, color='red', marker = 'x',linestyle='--',
                   markersize = 5, label = 'Pyomo Accuracy')

          if valid_y :
              rl_mean_accuracy = np.mean(valid_y)
              ax2.axhline(rl_mean_accuracy, color = 'blue', linestyle = ':', linewidth = 2,label=f'Mean Valid Accuracy ({rl_mean_accuracy:.4f})')

          pyomo_accuracies_no_violations = [acc for acc in pyomo_accuracies if acc > 0]
          pyomo_violation_rate = (len(pyomo_accuracies) - len(pyomo_accuracies_no_violations))/ len(pyomo_accuracies)

          pyomo_mean_accuracy = np.mean(pyomo_accuracies_no_violations)
          ax2.axhline(pyomo_mean_accuracy, color='darkred', linestyle=':', linewidth=2,
             label=f'Mean Accuracy Pyomo ({pyomo_mean_accuracy:.4f})')

          ax2.set_title('Evaluation Accuracy', fontsize=16)
          ax2.set_xlabel('Episod', fontsize=12)
          ax2.set_ylabel('Final Min Accuracy', fontsize=12)
          ax2.set_ylim(0, 1.05)
          ax2.legend(fontsize=10)
          ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

          plt.tight_layout()
          fig2.savefig(os.path.join(latest_experiment_path, 'accuracy_comparison_plot.png'))
          plt.close(fig2)
  except(KeyError,IndexError) as e:
      print(f"ERROR IN VALIDATION DATA: {e}")


  try :
      if not df_progress.empty and 'episode_reward_mean' in df_progress.columns:
          fig_reward, ax_reward = plt.subplots(figsize=(14,7))

          x_axis = df_progress.index
          y_axis = df_progress['episode_reward_mean']

          auc = np.trapz(y_axis, x_axis)

          if len(y_axis) < smooth:
              smooth = len(y_axis)


          if smooth > 1:

              y_window = np.ones(smooth)
              x_vals = np.asarray(y_axis)
              z_ones = np.ones(len(x_vals))

              smoothed_y = np.convolve(x_vals, y_window, 'same') / np.convolve(z_ones, y_window, 'same')
              y_axis = smoothed_y

          ax_reward.plot(x_axis, y_axis, color='blue', linestyle='-', linewidth=2,
                         label=f'Mean Training Reward (AUC: {auc:.2e})')

          ax_reward.set_title('Training Reward', fontsize=16)
          ax_reward.set_xlabel('Training Iterations', fontsize=12)
          ax_reward.set_ylabel('Mean Reward', fontsize=12)
          ax_reward.legend(fontsize=10)
          ax_reward.grid(True, which='both', linestyle='--', linewidth=0.5)

          plt.tight_layout()
          fig_reward.savefig(os.path.join(latest_experiment_path,'training_reward_plot.png'))
          plt.close(fig_reward)

  except (KeyError,Exception) as e :
      print(f"ERROR : {e}")

  if violation_rate is not None :
      file_name = os.path.join(latest_experiment_path, "violation_rate.txt")
      with open(file_name, 'w') as f:
          f.write(f"Violation Rate: {violation_rate:.2%}\n")
          f.write(f"Pyomo Violation Rate: {pyomo_violation_rate:.2%}")



def acc_violation_evolution():
    project_root = os.getcwd()
    base_output_dir = os.path.join(project_root, 'OUTPUT', __package__)
    latest_experiment_path = get_latest_experiment_path(base_output_dir)
    #latest_experiment_path = './OUTPUT/PPO_AgentSelectionEnv_2025-12-08_13-43-39.707935'
    progress_file_path = os.path.join(latest_experiment_path, 'progress.csv')
    evaluations_file_path = os.path.join(latest_experiment_path, 'evaluations.json')
    result_file_path = os.path.join(latest_experiment_path, 'result.json')

    try:
        with open(evaluations_file_path, 'r') as f:
            eval_data = json.load(f)
    except FileNotFoundError as e:
        print(f" NO FILE FOUND: {e}")
        exit()
    

    violations = []
    min_accuracies = []
    for evaluation in eval_data['evaluations']:
        vios = evaluation['custom_metrics']['violation']
        violation_rate = np.mean(vios)
        violations.append(violation_rate)

        final_accuracies = evaluation['custom_metrics']['final_min_accuracy']
        mean_accuracy = np.mean(final_accuracies)
        min_accuracies.append(mean_accuracy)

#plot violation evolution

    plt.style.use('seaborn-v0_8-whitegrid')

    fig, ax1 = plt.subplots(figsize=(14, 7))
    ax1.plot(range(len(violations)), violations, label='Violation Rate', color='red', linewidth=2)
    ax1.set_xlabel('Evaluation Episode', fontsize=12)
    ax1.set_ylabel('Violation Rate', color='red', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='red')
    plt.title('Evolution of Violation Rate ', fontsize=16)
    fig.tight_layout()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.savefig(os.path.join(latest_experiment_path, 'violation_evolution.png'))
    plt.close(fig)

#plot accuracy evolution
    fig, ax2 = plt.subplots(figsize=(14, 7))
    ax2.plot(range(len(min_accuracies)), min_accuracies, label='Mean Min Accuracy', color='blue', linewidth=2)
    ax2.set_xlabel('Evaluation Episode', fontsize=12)
    ax2.set_ylabel('Mean Min Accuracy', color='blue', fontsize=12)  
    ax2.tick_params(axis='y', labelcolor='blue')
    plt.title('Evolution of Mean Min Accuracy ', fontsize=16)
    fig.tight_layout()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.savefig(os.path.join(latest_experiment_path, 'accuracy_evolution.png'))
    plt.close(fig)

def multi_path_analysis(p1, p2=None, p3=None, p4=None, p5=None, descr=None, smooth=50):

    plt.style.use('seaborn-v0_8-whitegrid')
    fig1, ax1 = plt.subplots(figsize=(14, 7))
    fig2, ax2 = plt.subplots(figsize=(14, 7))
    fig3, ax3 = plt.subplots(figsize=(14, 7))
    base_experiment_dir = os.path.join(os.getcwd(), 'OUTPUT', __package__)
    multi_plots_dir = os.path.join(base_experiment_dir, 'multi_plots')
    os.makedirs(multi_plots_dir, exist_ok=True)


    p = [p1,p2,p3,p4,p5]
    if descr is None:
        descr = [None] * 5

    for idx, i in enumerate(p):
        if i is None:
            continue
        latest_experiment_path = os.path.join(base_experiment_dir, i)
        progress_file_path = os.path.join(latest_experiment_path, 'progress.csv')
        evaluations_file_path = os.path.join(latest_experiment_path, 'evaluations.json')
        result_file_path = os.path.join(latest_experiment_path, 'result.json')
        
        try:
            df_progress = pd.read_csv(progress_file_path)
            with open(evaluations_file_path, 'r') as f:
                eval_data = json.load(f)
        except FileNotFoundError as e:
            print(f" NO FILE FOUND: {e}")
            exit()

    

        violations = []
        min_accuracies = []
        for evaluation in eval_data['evaluations']:
            vios = evaluation['custom_metrics']['violation']
            violation_rate = np.mean(vios)
            violations.append(violation_rate)

            final_accuracies = evaluation['custom_metrics']['final_min_accuracy']
            mean_accuracy = np.mean(final_accuracies)
            min_accuracies.append(mean_accuracy)

        try:
            if not df_progress.empty and 'episode_reward_mean' in df_progress.columns:
                x_axis_rew = df_progress.index
                y_axis_rew = df_progress['episode_reward_mean']

                auc = np.trapz(y_axis_rew, x_axis_rew)
                #ax_reward.plot(x_axis_rew, y_axis_rew, ..., label=f'Mean Training Reward (AUC: {auc:.2e})')

                if smooth > 1:
                    y_window = np.ones(smooth)
                    x_vals = np.asarray(y_axis_rew)
                    z_ones = np.ones(len(x_vals))

                    smoothed_y = np.convolve(x_vals, y_window, 'same') / np.convolve(z_ones, y_window, 'same')
                    y_axis_rew = smoothed_y
        except (KeyError, Exception) as e:
            print(f"ERROR : {e}")


        label = descr[idx] if descr[idx] else f'Path {idx+1}'
        ax1.plot(range(len(violations)), violations, label=label, linewidth=2)
        ax2.plot(range(len(min_accuracies)), min_accuracies, label=label, linewidth=2)
        ax3.plot(x_axis_rew, y_axis_rew, label=label + f' (AUC: {auc:.2e})', linewidth=2)

    ax1.legend(fontsize=10)
    ax2.legend(fontsize=10)
    ax3.legend(fontsize=10)

    ax1.set_xlabel('Evaluation Episode', fontsize=12)
    ax1.set_ylabel('Violation Rate', fontsize=12)
    ax1.tick_params(axis='y')
    ax1.set_title('Evolution of Violation Rate ', fontsize=16)
    fig1.tight_layout()
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
    fig1.savefig(os.path.join(multi_plots_dir, 'violation_evolution.png'))
    plt.close(fig1)

    ax2.set_xlabel('Evaluation Episode', fontsize=12)
    ax2.set_ylabel('Mean Min Accuracy', fontsize=12)  
    ax2.tick_params(axis='y')
    ax2.set_title('Evolution of Mean Min Accuracy ', fontsize=16)
    fig2.tight_layout()
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)
    fig2.savefig(os.path.join(multi_plots_dir, 'accuracy_evolution.png'))
    plt.close(fig2)

    ax3.set_xlabel('Mean Reward', fontsize=12)
    ax3.set_ylabel('Iteration', fontsize=12)  
    ax3.tick_params(axis='y')
    ax3.set_title('Mean Reward Evolution', fontsize=16)
    fig3.tight_layout()
    ax3.grid(True, which='both', linestyle='--', linewidth=0.5)
    fig3.savefig(os.path.join(multi_plots_dir, 'training_reward_plot.png'))

    plt.close(fig3)

#analisys()
#acc_violation_evolution()
#multi_path_analysis('PPO_AgentSelectionEnv_2025-12-16_18-37-03.796700',
#                    'PPO_AgentSelectionEnv_2025-12-16_18-26-14.639117',
#                    descr=['Experiment 1','Experiment 2'])

