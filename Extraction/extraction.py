import copy
import random
import time

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from Utils.helps import choose_seed


class Extraction:
    def __init__(self, args, nx_graph, nodefeats, communities):
        self.args = args                                       # 存储超参数对象
        self.nx_graph = nx_graph                               # 存储 NetworkX 图对象
        self.nodefeats = nodefeats                             # 存储节点特征矩阵
        self.communities = communities                         # 存储真实社区列表
        self.degree, self.att_degree = self.prepare()          # 调用 prepare 计算并缓存度数与属性度数

    def prepare(self):
        degree_dict = dict(self.nx_graph.degree())          # 获取每个节点的度数，转为字典
        all_nodes = sorted(self.nx_graph.nodes())                     # 按节点编号排序，保证顺序一致
        degree = np.array([degree_dict[node] for node in all_nodes])  # 按顺序把度数放进 numpy 数组

        att_degree_vector = self.nodefeats.sum(axis=0) - 1            # 计算属性维度上的总权重向量（自身不计）
        att_degree = self.nodefeats.dot(att_degree_vector.T)          # 每个节点的“属性度数”等于它与其它节点属性相似度之和

        return degree, att_degree                                     # 返回拓扑度数数组和属性度数数组

    # def return_pre_community(self, seed):
    #     ...（已注释掉的旧实现，略）...

    def return_pre_community(self, seed):
        pre_com = {seed}                                       # 初始化预挖掘社区仅含种子节点

        top_cut = self.degree[seed]                            # 当前社区对外的拓扑割边数，初始为种子度数
        c_degree = self.degree[seed]                           # 当前社区内部总度数
        total_degree = np.sum(self.degree)                     # 全图总度数

        att_cut = self.att_degree[seed]                        # 当前社区对外的属性割边数，初始为种子属性度数
        c_att_degree = self.att_degree[seed]                 # 当前社区内部总属性度数
        total_att_degree = np.sum(self.att_degree)             # 全图总属性度数

        att = copy.deepcopy(self.nodefeats[seed, :])           # 复制种子节点的特征向量，用于后续增量计算属性割

        P, Q, C = {seed}, {seed}, {seed}                     # P: 当前已访问节点；Q: 本轮新增节点；C: 已加入社区节点
        min_conductance = 1                                    # 记录最小传导率，初始设为 1（最大值）
        for i in range(self.args.k):                         # 按最大扩张步数 k 进行迭代
            for v in P:                                        # 把 P 中所有节点的邻居并入 P，完成一轮扩张
            
                temp = list(self.nx_graph.neighbors(v))
                P = P | set(temp)

            Q = P - Q                                          # Q 保存本轮真正新扩张的节点

            for v in Q:                                        # 逐个把新节点纳入社区并更新指标
                top_cut = top_cut + self.degree[v] - 2 * len(C & set(list(self.nx_graph.neighbors(v))))  # 更新拓扑割边数
                c_degree += self.degree[v]                     # 更新社区内部总度数

                v_vector = self.nodefeats[v, :]                # 取出当前节点特征
                att_cut = att_cut + self.att_degree[v] - 2 * v_vector.dot(att.T)  # 更新属性割边数
                c_att_degree += self.att_degree[v]             # 更新社区内部总属性度数

                att += v_vector                                  # 把当前节点特征累加到社区总特征，供下一轮使用
                C.add(v)                                         # 把节点正式加入社区集合

            top_con = top_cut / min(c_degree, total_degree - c_degree)  # 计算拓扑传导率
            att_con = att_cut / min(c_att_degree, total_att_degree - c_att_degree)  # 计算属性传导率

            Q = P                                              # 备份本轮 P 供下轮差分使用

            conductance = self.args.alpha * top_con + (1 - self.args.alpha) * att_con  # 加权综合传导率

            if i == 0:                                         # 第一轮直接记录
                min_conductance = conductance
                pre_com = pre_com | P
            else:                                              # 后续轮若传导率更小则更新
                if conductance < min_conductance:
                    min_conductance = conductance
                    pre_com = pre_com | P

        return pre_com                                         # 返回传导率最小的一层扩张结果

    def extract(self):
        print("Start extracting preliminary community...")   # 提示开始提取

        train_pre_coms = []                                    # 存储每个真实社区对应的预挖掘社区

        start_time = time.time()                               # 计时开始

        for com in self.communities:                           # 遍历每个真实社区
            seed = choose_seed(com, self.nx_graph)           # 用工具函数从社区中选一个种子节点
            train_pre_coms.append(list(self.return_pre_community(seed)))  # 预挖掘并转成列表保存

        end_time = time.time()                                 # 计时结束
        print("time=", end_time - start_time)                # 打印耗时
        print("")                                              # 空行美化输出

        return train_pre_coms                                  # 返回所有预挖掘社区列表
