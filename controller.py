import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from rollout import Rollout

class Controller:
    def __init__(self, params):
        self.project_root = os.path.dirname(os.path.abspath(__file__))
        self.device_num = params.device_num
        self.task_num = params.task_num
        self.train_time_slots = params.train_time_slots
        # Rollout 在训练时使用 train_time_slots + 1 个时隙。
        self.device_num = params.device_num
        self.total_tasks_per_device_episode = max(1, (self.train_time_slots + 1) * self.task_num**self.device_num)
        
        # train
        self.train_episodes = params.train_episodes
        self.visu_freq = params.visu_freq
        self.results_dir = self._normalize_dir(params.results_dir)
        self.weights_dir = self._normalize_dir(params.weights_dir)
        self.resume_training = bool(getattr(params, "resume_training", True))
        self.checkpoint_freq = max(1, int(getattr(params, "checkpoint_freq", 1)))
        self.checkpoint_name = str(getattr(params, "checkpoint_name", "training_checkpoint.pkl")).strip()
        if not self.checkpoint_name:
            self.checkpoint_name = "training_checkpoint.pkl"
        self.checkpoint_path = os.path.join(self.weights_dir, self.checkpoint_name)
        self.training_log_path = os.path.join(self.results_dir, "training_resume.log")
        self.use_attention_value = bool(getattr(params, "use_attention_value", False))
        # train results
        self.joint_reward_col = []
        self.device_rewards_col = []
        self.joint_cost_col = []
        self.device_costs_col = []
        self.edge_comp_ql_col = []
        self.device_comp_qls_col = []
        self.device_comp_dlys_col = []
        self.device_csum_engys_col = []
        self.device_comp_expns_col = []
        self.device_overtime_nums_col = []
        self.num=params.num
        # evaluate
        self.eval_episodes = params.eval_episodes
        
        # rollout
        self.rollout = Rollout(params)

        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.weights_dir, exist_ok=True)

    def _normalize_dir(self, dir_path):
        raw_dir = str(dir_path).strip()
        if not raw_dir:
            raw_dir = "."
        if os.path.isabs(raw_dir):
            abs_dir = os.path.normpath(raw_dir)
        else:
            abs_dir = os.path.normpath(os.path.join(self.project_root, raw_dir))
        return abs_dir + os.sep

    def _log_message(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}\n"
        with open(self.training_log_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def _save_checkpoint(self, episode):
        checkpoint_data = {
            "episode": int(episode),
            "joint_reward_col": self.joint_reward_col,
            "device_rewards_col": self.device_rewards_col,
            "joint_cost_col": self.joint_cost_col,
            "device_costs_col": self.device_costs_col,
            "edge_comp_ql_col": self.edge_comp_ql_col,
            "device_comp_qls_col": self.device_comp_qls_col,
            "device_comp_dlys_col": self.device_comp_dlys_col,
            "device_csum_engys_col": self.device_csum_engys_col,
            "device_comp_expns_col": self.device_comp_expns_col,
            "device_overtime_nums_col": self.device_overtime_nums_col,
            "rollout_state": self.rollout.get_training_state(),
        }

        tmp_path = self.checkpoint_path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(checkpoint_data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.checkpoint_path)
        self._log_message(f"checkpoint saved: episode={episode}, path={self.checkpoint_path}")

    def _load_checkpoint(self):
        if not os.path.exists(self.checkpoint_path):
            self._log_message(f"checkpoint not found, start from scratch: {self.checkpoint_path}")
            return 1

        try:
            with open(self.checkpoint_path, "rb") as f:
                checkpoint_data = pickle.load(f)

            self.joint_reward_col = checkpoint_data.get("joint_reward_col", [])
            self.device_rewards_col = checkpoint_data.get("device_rewards_col", [])
            self.joint_cost_col = checkpoint_data.get("joint_cost_col", [])
            self.device_costs_col = checkpoint_data.get("device_costs_col", [])
            self.edge_comp_ql_col = checkpoint_data.get("edge_comp_ql_col", [])
            self.device_comp_qls_col = checkpoint_data.get("device_comp_qls_col", [])
            self.device_comp_dlys_col = checkpoint_data.get("device_comp_dlys_col", [])
            self.device_csum_engys_col = checkpoint_data.get("device_csum_engys_col", [])
            self.device_comp_expns_col = checkpoint_data.get("device_comp_expns_col", [])
            self.device_overtime_nums_col = checkpoint_data.get("device_overtime_nums_col", [])

            rollout_state = checkpoint_data.get("rollout_state")
            if rollout_state is not None:
                self.rollout.load_training_state(rollout_state)

            last_episode = int(checkpoint_data.get("episode", 0))
            resume_episode = last_episode + 1
            self._log_message(f"checkpoint loaded: last_episode={last_episode}, resume_from={resume_episode}")
            return resume_episode
        except Exception as exc:
            self._log_message(f"checkpoint load failed, restart from scratch: {exc}")
            return 1
        
    def train(self):
        train_start = datetime.now()
        self._log_message(
            f"train start: total_episodes={self.train_episodes}, checkpoint_freq={self.checkpoint_freq}"
        )

        start_episode = 1
        if self.resume_training:
            start_episode = self._load_checkpoint()

        if start_episode > self.train_episodes:
            self._log_message(
                f"nothing to train: start_episode={start_episode} > train_episodes={self.train_episodes}"
            )
            return

        last_completed_episode = start_episode - 1
        try:
            for e_id in range(start_episode, self.train_episodes + 1): 
                print("------------------train episode: " + str(e_id) + "------------------")
                joint_reward, device_rewards, \
                joint_cost, device_costs, \
                edge_comp_ql, device_comp_qls, \
                device_comp_dlys, device_csum_engys, \
                device_comp_expns, device_overtime_nums = self.rollout.run(e_id)
            
            
                # collect
                self.joint_reward_col.append(joint_reward)
                self.device_rewards_col.append(device_rewards)
                self.joint_cost_col.append(joint_cost)
                self.device_costs_col.append(device_costs)
                self.edge_comp_ql_col.append(edge_comp_ql)
                self.device_comp_qls_col.append(device_comp_qls)
                self.device_comp_dlys_col.append(device_comp_dlys)
                self.device_csum_engys_col.append(device_csum_engys)
                self.device_comp_expns_col.append(device_comp_expns)
                self.device_overtime_nums_col.append(device_overtime_nums)
            
                if e_id % self.visu_freq  == 0:
                    episode_num = len(self.joint_reward_col)
                    self.visualize(episode_num)  
                    #self.rollout.cld_agent.plot_losses(episode_num)

                if e_id %1000 == 0:
                    if not os.path.exists(self.results_dir):
                        os.makedirs(self.results_dir)
                    num = 1
                
                    # 保存为csv文件
                    if e_id % 1000 == 0:  # 每1000轮保存一次数据
                        num = self.num  # num为str类型
                        if not os.path.exists(self.results_dir):
                            os.makedirs(self.results_dir)
                        with open(self.results_dir + f"main_result{num}joint_rewards_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.joint_reward_col, f)
                        with open(self.results_dir + f"main_result{num}device_rewards_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.device_rewards_col, f)
                        with open(self.results_dir + f"main_result{num}joint_costs_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.joint_cost_col, f)
                        with open(self.results_dir + f"main_result{num}device_costs_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.device_costs_col, f)
                        with open(self.results_dir + f"main_result{num}edge_comp_qls_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.edge_comp_ql_col, f)
                        with open(self.results_dir + f"main_result{num}device_comp_qls_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.device_comp_qls_col, f)
                        with open(self.results_dir + f"main_result{num}device_comp_dlys_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.device_comp_dlys_col, f)
                        with open(self.results_dir + f"main_result{num}device_csum_engys_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.device_csum_engys_col, f)
                        with open(self.results_dir + f"main_result{num}device_comp_expns_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.device_comp_expns_col, f)
                        with open(self.results_dir + f"main_result{num}device_overtime_nums_" + str(e_id) + ".pkl", "wb") as f:
                            pickle.dump(self.device_overtime_nums_col, f)

                if e_id % self.checkpoint_freq == 0 or e_id == self.train_episodes:
                    self._save_checkpoint(e_id)

                last_completed_episode = e_id
        except Exception as exc:
            self._log_message(f"train interrupted by exception at episode={last_completed_episode}: {exc}")
            if last_completed_episode >= start_episode:
                self._save_checkpoint(last_completed_episode)
            raise
        finally:
            if last_completed_episode >= start_episode:
                self._save_checkpoint(last_completed_episode)
            duration = datetime.now() - train_start
            self._log_message(
                f"train end: last_episode={last_completed_episode}, elapsed={duration}"
            )
                
    def evaluate(self):
        joint_reward = 0
        device_rewards = np.zeros([self.device_num], dtype = np.float32)
        joint_cost = 0
        device_costs = np.zeros([self.device_num], dtype = np.float32)
        device_comp_qls = np.zeros([self.device_num], dtype = np.float32)
        device_comp_dlys = np.zeros([self.device_num], dtype = np.float32)
        device_csum_engys = np.zeros([self.device_num], dtype = np.float32)
        device_comp_expns = np.zeros([self.device_num], dtype = np.float32)
        device_overtime_nums = np.zeros([self.device_num], dtype = np.float32)
        
        for e_id in range(1, self.eval_episodes + 1):
            joint_reward_, device_rewards_, \
            joint_cost_, device_costs_, device_comp_qls_, \
            device_comp_dlys_, device_csum_engys_, \
            device_comp_expns_, device_overtime_nums_ = self.rollout.run(e_id)
            
            joint_reward += joint_reward_
            device_rewards += device_rewards_
            joint_cost += joint_cost_
            device_costs += device_costs_
            device_comp_qls += device_comp_qls_
            device_comp_dlys += device_comp_dlys_
            device_csum_engys += device_csum_engys_
            device_comp_expns += device_comp_expns_
            device_overtime_nums += device_overtime_nums_
            
        # average
        joint_reward /= self.eval_episodes
        device_rewards /= self.eval_episodes
        joint_cost /= self.eval_episodes
        device_costs /= self.eval_episodes
        device_comp_qls /= self.eval_episodes
        device_comp_dlys /= self.eval_episodes
        device_csum_engys /= self.eval_episodes
        device_comp_expns /= self.eval_episodes
        device_overtime_nums /= self.eval_episodes
        
        return joint_reward, device_rewards, \
               joint_cost, device_costs, device_comp_qls, \
               device_comp_dlys, device_csum_engys, \
               device_comp_expns, device_overtime_nums
    def moving_average(self, data, window_size=20):
        """对数据进行滑动平均处理"""
        if len(data) < window_size:
            return np.array(data)
        return np.convolve(data, np.ones(window_size)/window_size, mode='valid')
    def visualize(self, episode_num):  # 可视化方法
        # x-axis
        x = np.array(range(episode_num))  # 横坐标为轮数
      

        window_size = 20  # 滑动窗口大小，可根据需要调整

        # 创建或清空txt文件
        txt_file_path = self.results_dir + f"/visualization_data_{episode_num}.txt"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
        with open(txt_file_path, "w") as f:
            f.write(f"Episode: {episode_num}\n")
            f.write("="*20 + "\n")

        def save_to_txt(file_handle, title, data):
            file_handle.write(f"{title}:\n")
            np.savetxt(file_handle, data, fmt="%.6f", delimiter=", ")
            file_handle.write("\n" + "="*20 + "\n")

        # joint reward
        fig1 = plt.figure(figsize = (12, 8))
        ax1 = fig1.add_subplot(1, 1, 1)
        y = np.array(self.joint_reward_col)
        y_ma = self.moving_average(y, window_size)
        x_ma = np.arange(len(y_ma))
        ax1.plot(x_ma, y_ma, marker = ".", linewidth = 3, label="Joint Reward")
        ax1.grid(True)
        ax1.set_xlabel(xlabel = "Episodes", fontsize = 18)
        ax1.set_ylabel(ylabel = "Joint Reward", fontsize = 18)
        ax1.tick_params(axis = 'both', labelsize = 18)
        ax1.legend()
        with open(txt_file_path, "a") as f:
            save_to_txt(f, "Joint Reward (Smoothed)", y_ma)

        # device reward
        fig2 = plt.figure(figsize = (12, 8))
        ax2 = fig2.add_subplot(1, 1, 1)
        y = np.array(self.device_rewards_col)
        # 均值曲线
        mean_y = np.mean(y, axis=1)
        mean_y_ma = self.moving_average(mean_y, window_size)
        x_mean_ma = np.arange(len(mean_y_ma))
        ax2.plot(x_mean_ma, mean_y_ma, marker=".", linewidth=3, color="black", label="Mean Reward")
        with open(txt_file_path, "a") as f:
            save_to_txt(f, "device Reward (Mean, Smoothed)", mean_y_ma)
        # 单智能体曲线
        for i in range(self.device_num):
            y_ma = self.moving_average(y[:, i], window_size)
            x_ma = np.arange(len(y_ma))
            ax2.plot(x_ma, y_ma, marker = ".", linewidth = 3, label=f"device {i}")
            with open(txt_file_path, "a") as f:
                save_to_txt(f, f"device {i} Reward (Smoothed)", y_ma)
        ax2.legend()
        ax2.grid(True)
        ax2.set_xlabel(xlabel = "Episodes", fontsize = 18)
        ax2.set_ylabel(ylabel = "device Reward", fontsize = 18)
        ax2.tick_params(axis = 'both', labelsize = 18)

        # device computing-queue length
        fig6 = plt.figure(figsize = (12, 8))
        ax6 = fig6.add_subplot(1, 1, 1)
        y = np.array(self.device_comp_qls_col)
        mean_y = np.mean(y, axis=1)
        mean_y_ma = self.moving_average(mean_y, window_size)
        x_mean_ma = np.arange(len(mean_y_ma))
        ax6.plot(x_mean_ma, mean_y_ma, marker=".", linewidth=3, color="black", label="Mean Queue Length")
        with open(txt_file_path, "a") as f:
            save_to_txt(f, "device Computing Queue Length (Mean, Smoothed)", mean_y_ma)
        for i in range(self.device_num):
            y_ma = self.moving_average(y[:, i], window_size)
            x_ma = np.arange(len(y_ma))
            ax6.plot(x_ma, y_ma, marker = ".", linewidth = 3, label=f"device {i}")
            with open(txt_file_path, "a") as f:
                save_to_txt(f, f"device {i} Computing Queue Length (Smoothed)", y_ma)
        ax6.legend()
        ax6.grid(True)
        ax6.set_xlabel(xlabel = "Episodes", fontsize = 18)
        ax6.set_ylabel(ylabel = "device Computation-Queue Length (Gcycles)", fontsize = 18)
        ax6.tick_params(axis = 'both', labelsize = 18)

        # device cmputation-delay
        fig7 = plt.figure(figsize = (12, 8))
        ax7 = fig7.add_subplot(1, 1, 1)
        y = np.array(self.device_comp_dlys_col)
        mean_y = np.mean(y, axis=1)
        mean_y_ma = self.moving_average(mean_y, window_size)
        x_mean_ma = np.arange(len(mean_y_ma))
        ax7.plot(x_mean_ma, mean_y_ma, marker=".", linewidth=3, color="black", label="Mean Delay")
        with open(txt_file_path, "a") as f:
            save_to_txt(f, "device Computation Delay (Mean, Smoothed, ms)", mean_y_ma)
        for i in range(self.device_num):
            y_ma = self.moving_average(y[:, i], window_size)
            x_ma = np.arange(len(y_ma))
            ax7.plot(x_ma, y_ma, marker = ".", linewidth = 3, label=f"device {i}")
            with open(txt_file_path, "a") as f:
                save_to_txt(f, f"device {i} Computation Delay (Smoothed, s)", y_ma)
        ax7.legend()
        ax7.grid(True)
        ax7.set_xlabel(xlabel = "Episodes", fontsize = 18)
        ax7.set_ylabel(ylabel = "Task Computation-Delay (s)", fontsize = 18)
        ax7.tick_params(axis = 'both', labelsize = 18)

        # device consumed-energy
        fig8 = plt.figure(figsize = (12, 8))
        ax8 = fig8.add_subplot(1, 1, 1)
        y = np.array(self.device_csum_engys_col) 
        mean_y = np.mean(y, axis=1)
        mean_y_ma = self.moving_average(mean_y, window_size)
        x_mean_ma = np.arange(len(mean_y_ma))
        ax8.plot(x_mean_ma, mean_y_ma, marker=".", linewidth=3, color="black", label="Mean Energy")
        with open(txt_file_path, "a") as f:
            save_to_txt(f, "device Consumed Energy (Mean, Smoothed, mJ)", mean_y_ma)
        for i in range(self.device_num):
            y_ma = self.moving_average(y[:, i], window_size)
            x_ma = np.arange(len(y_ma))
            ax8.plot(x_ma, y_ma, marker = ".", linewidth = 3, label=f"device {i}")
            with open(txt_file_path, "a") as f:
                save_to_txt(f, f"device {i} Consumed Energy (Smoothed, mJ)", y_ma)
        ax8.legend()
        ax8.grid(True)
        ax8.set_xlabel(xlabel = "Episodes", fontsize = 18)
        ax8.set_ylabel(ylabel = "Task Energy-Consumption (J)", fontsize = 18)
        ax8.tick_params(axis = 'both', labelsize = 18)

        # device overtime-rate
        fig10 = plt.figure(figsize = (12, 8))
        ax10 = fig10.add_subplot(1, 1, 1)
        y = np.array(self.device_overtime_nums_col) / self.total_tasks_per_device_episode
        mean_y = np.mean(y, axis=1)
        mean_y_ma = self.moving_average(mean_y, window_size)
        x_mean_ma = np.arange(len(mean_y_ma))
        ax10.plot(x_mean_ma, mean_y_ma, marker=".", linewidth=3, color="black", label="Mean Overtime Rate")
        with open(txt_file_path, "a") as f:
            save_to_txt(f, "device Overtime Rate (Mean, Smoothed)", mean_y_ma)
        for i in range(self.device_num):
            y_ma = self.moving_average(y[:, i], window_size)
            x_ma = np.arange(len(y_ma))
            ax10.plot(x_ma, y_ma, marker = ".", linewidth = 3, label=f"device {i}")
            with open(txt_file_path, "a") as f:
                save_to_txt(f, f"device {i} Overtime Rate (Smoothed)", y_ma)
        ax10.legend()
        ax10.grid(True)
        ax10.set_xlabel(xlabel = "Episodes", fontsize = 18)
        ax10.set_ylabel(ylabel = "device Overtime Rate", fontsize = 18)
        ax10.tick_params(axis = 'both', labelsize = 18)
        
      
        # plt.show()  # 显示所有图像（可选）
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
        fig1.savefig(self.results_dir 
                     + "/joint_reward_" + str(episode_num) + ".png")  # 保存联合奖励图
        fig2.savefig(self.results_dir 
                     + "/device_rewards_" + str(episode_num) + ".png")  # 保存device奖励图
        # fig3.savefig(self.results_dir 
        #              + "/joint_cost_" + str(episode_num) + ".png")
        # fig4.savefig(self.results_dir 
        #              + "/device_costs_" + str(episode_num) + ".png")
        fig6.savefig(self.results_dir 
                     + "/device_comp_qls_" + str(episode_num) + ".png")  # 保存队列长度图
        fig7.savefig(self.results_dir 
                     + "/device_comp_dlys_" + str(episode_num) + ".png")  # 保存延迟图
        fig8.savefig(self.results_dir 
                     + "/device_csum_engys_" + str(episode_num) + ".png")  # 保存能耗图
        # fig9.savefig(self.results_dir 
        #              + "/device_comp_expns_" + str(episode_num) + ".png")
        fig10.savefig(self.results_dir 
                     + "/device_overtime_rate_" + str(episode_num) + ".png")  # 保存超时率图
        

        plt.close()  # 关闭所有画布，释放内存