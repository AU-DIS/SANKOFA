import os
import json
import pdb
import time
import argparse
import logging
import random
import itertools
import numpy as np
import pandas as pd
import scipy.sparse as sp
import networkx as nx
from time import time
from src.base import KnowledgeGraph

from itertools import chain
from src.base import KnowledgeGraph, YAGO, DBPedia, Freebase, MetaQA
from src.path import DBPEDIA_DATA_DIR, YAGO_DATA_DIR, METAQA_DATA_DIR, METAQA_DATA_DIR_ABLATION, ENCODING
from src.user import query_log_by_mids, query_log_by_topics
from src.glimpse import SummaryMethod, GLIMPSE
from src.metrics import total_query_log_metrics, average_query_log_metrics
import src.qadgosis.main as qadgosis


DETAILED_LOGGING = True
DETAILED_PRINTING = False

METHODS = {
    'glimpse': SummaryMethod(GLIMPSE, 'GLIMPSE'),
    # 'glimpse-2': SummaryMethod(GLIMPSE, 'GLIMPSE-2', power=2),
    # 'mc': SummaryMethod(QADGOSIS, 'MC')
}


class SummaryGraph(KnowledgeGraph):
    def __init__(self, KG, top_k_nodes, max_triples=None):
        super().__init__()
        self.parent_ = KG
        self.top_k_nodes = set(top_k_nodes)
        self.max_triples = max_triples
        self.triple_count = 0
        self.triples_set = set()
        self.build_summary()

    def build_summary(self):
        for e1 in self.top_k_nodes:
            if self.max_triples and self.triple_count >= self.max_triples:
                break
            if e1 not in self.parent().entity_id_:
                continue
            if e1 in self.parent().triples_:
                for r, neighbors in self.parent().triples_[e1].items():
                    for e2 in neighbors:
                        if e2 in self.top_k_nodes:
                            self._try_add_triple((e1, r, e2))
                            if self._limit_reached(): return
            for e2, rel_dict in self.parent().triples_.items():
                for r, neighbors in rel_dict.items():
                    if e1 in neighbors and e2 in self.top_k_nodes:
                        self._try_add_triple((e2, r, e1))
                        if self._limit_reached(): return

        if self.max_triples and self.triple_count < self.max_triples:
            print(f"Adding related random triples to reach {self.max_triples}.")
            attempts = 0
            while self.triple_count < self.max_triples and attempts < 10 * self.max_triples:
                self.add_related_random_triple()
                attempts += 1

    def parent(self):
        return self.parent_

    def _limit_reached(self):
        return self.max_triples and self.triple_count >= self.max_triples

    def _try_add_triple(self, triple):
        if triple not in self.triples_set:
            self.add_triple(triple)
            self.triples_set.add(triple)
            self.triple_count += 1

    def add_related_random_triple(self):
        if self._limit_reached(): return
        e1 = random.choice(list(self.top_k_nodes))
        if e1 in self.parent().triples_:
            r_list = list(self.parent().triples_[e1].keys())
            if r_list:
                r = random.choice(r_list)
                e2_list = list(self.parent().triples_[e1][r])
                if e2_list:
                    e2 = random.choice(e2_list)
                    self._try_add_triple((e1, r, e2))
                    return
        for e2, rel_dict in self.parent().triples_.items():
            for r, neighbors in rel_dict.items():
                if e1 in neighbors:
                    self._try_add_triple((e2, r, e1))
                    return


def flatten_list(nested_list):
    for item in nested_list:
        if isinstance(item, list):
            yield from flatten_list(item)
        else:
            yield item


def sliding_window(window_size=2, training_set=None, summary=None, i=None, test_weights=None):
    data = []
    timesteps = sorted(training_set.keys())
    for j in range(len(timesteps) - window_size + 1):
        t1, t2 = timesteps[j:j + window_size]
        if t2 <= i and i != 0:
            t1_weight = test_weights[t1]
            t2_weight = test_weights[t2]
            data_t1 = np.random.choice(training_set[t1], size=int(len(training_set[t1]) * t1_weight), replace=False)
            data_t2 = np.random.choice(training_set[t2], size=int(len(training_set[t2]) * t2_weight), replace=False)
            combined_data = np.concatenate((data_t1, data_t2))
            total_F1, _, _ = total_query_log_metrics(summary, combined_data)
            data.append({"Timestep Window": f"{t1}-{t2}", "Total F1": total_F1})
    return pd.DataFrame(data)


def process_all_timesteps(training_set=None, summary=None, i=None, test_weights=None):
    if training_set is None or test_weights is None:
        print("Error: training_set and test_weights must be provided.")
        return None

    output_data = []
    data = []
    timesteps = sorted(training_set.keys())

    for t in timesteps:
        if t in test_weights:
            sampled_data = np.random.choice(training_set[t], size=int(len(training_set[t]) * test_weights[t]), replace=False)
            sampled_data = [q for q in sampled_data if isinstance(q, dict) and 'Parse' in q]
            if not sampled_data:
                continue
            data.extend(sampled_data)

    data = list(flatten_list(data))
    total_F1, _, _ = total_query_log_metrics(summary, data)
    output_data.append({"Timestep Window": f"{i}", "Total F1": total_F1})
    return pd.DataFrame(output_data)


def process_summary_graph(top_k_nodes_dict, graphs, label, weights, test_data):
    """
    Processes the summary graph and computes metrics.

    :param top_k_nodes_dict: Dictionary of top-k nodes for each timestep.
    :param graphs: Dictionary of graphs for each timestep.
    :param label: Label for logging purposes.
    :param weights: Dictionary of weights for test data sampling.
    :param test_data: Dictionary of test data for each timestep.
    :return: Dictionary containing triples count for each timestep.
    """
    triples_no = {}
    future = []
    weighted_tests = []

    for key in top_k_nodes_dict.keys() & graphs.keys() & weights.keys():
        KG = graphs[key]
        top_k_nodes = top_k_nodes_dict[key]

        # Create a summary graph
        time_start = time()
        S = SummaryGraph(KG, top_k_nodes.keys(), max_triples=200)
        time_end = time()
        print(f"[{label}] Summary for {key} built in {time_end - time_start:.2f} seconds")
        print("Top-k nodes:", len(top_k_nodes))
        triples_no[key] = S.triple_count

        log = test_data[key]

        # Compute metrics
        total_F1, total_precision, total_recall = total_query_log_metrics(S, log)
        avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, log)
        future.append({"Timestep": key, "Total F1": total_F1})

        test_weights = weights[key]
        print("Test weights:", test_weights)

        # Process all timesteps
        df = process_all_timesteps(training_set=test_data, summary=S, i=key, test_weights=test_weights)
        weighted_tests.append(df)

    print(pd.DataFrame(future))
    print(pd.concat(weighted_tests, ignore_index=True))
    return triples_no


def answer_queries_in_log(graphs, triples_no_mc, training_data, test_data, method, weights):
    """
    Answers queries in the log and computes metrics.

    :param graphs: Dictionary of graphs for each timestep.
    :param triples_no_mc: Dictionary of triples count for each timestep.
    :param training_data: Dictionary of training data for each timestep.
    :param test_data: Dictionary of test data for each timestep.
    :param method: List of summarization methods to use.
    :param weights: Dictionary of weights for test data sampling.
    :return: DataFrame containing metrics for each timestep.
    """
    summary_methods = [METHODS[name] for name in method]
    future = []
    weighted_tests = []

    for summary_method in summary_methods:
        for i in graphs.keys() & triples_no_mc.keys() & weights.keys():
            KG = graphs[i]
            K = triples_no_mc[i]

            update_time_list = []
            acc_list = []
            test_weights = weights[i]

            if i == 0:
                print(f"Summarizing for query: {i}")
                t0 = time()
                S = summary_method(KG, K, training_data[i])
                runtime = time() - t0
                print("Runtime:", runtime)
                update_time_list.append(runtime)

                total_F1, total_precision, total_recall = total_query_log_metrics(S, test_data[i])
                avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, test_data[i])
                print(total_F1, total_precision, total_recall)
                print(avg_F1, avg_precision, avg_recall)

                future.append({"Timestep": i, "Total F1": total_F1})
                df = process_all_timesteps(training_set=test_data, summary=S, i=i, test_weights=test_weights)
                weighted_tests.append(df)

            else:
                print(f"Re-summarizing for query: {i}")
                t0 = time()

                keys = list(training_data.keys())
                target_index = keys.index(i)
                merged_logs = [training_data[key] for key in keys[:target_index + 1]]
                merged_logs = list(flatten_list(merged_logs))

                S = summary_method(KG, K, merged_logs)
                runtime = time() - t0
                print("Runtime:", runtime)
                update_time_list.append(runtime)

                total_F1, total_precision, total_recall = total_query_log_metrics(S, test_data[i])
                avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, test_data[i])
                future.append({"Timestep": i, "Total F1": total_F1})

                df = process_all_timesteps(training_set=test_data, summary=S, i=i, test_weights=test_weights)
                weighted_tests.append(df)

    print(pd.DataFrame(future))
    print(pd.concat(weighted_tests, ignore_index=True))
    return triples_no_mc

if __name__ == "__main__":
    subgraph_dir ='../PKG_EXP/DBpedia/dbpedia_subgraphs_int'
#DBPEDIA_DATA_DIR + "/subgraphs"  # Or pass as argument
    dynagraph, queries_, graphs, training_data, test_data = {}, {}, {}, {}, {}

    print("Loading all subgraph snapshots...")
    for i, file_name in enumerate(sorted(os.listdir(subgraph_dir))):
        start = time()  # Fixed: Use `time()` directly
        path = os.path.join(subgraph_dir, file_name)

        KG = DBPedia(rdf_gz=path)
        KG.load()
        KG.update_user(1)

        G = nx.DiGraph()
        for s, p, o in KG.triples():
            G.add_edge(s, o, predicate=p, weight=0.01)

        dynagraph[i] = G
        graphs[i] = KG

        topic_mids = random.sample(list(KG.triples_.keys()), k=9)
        query_log = query_log_by_mids(
            KG,
            topic_mids,
            200,
            topic_dist=np.ones(len(topic_mids))/len(topic_mids),
            shuffle=True,
            random_query_prob=0
        )

        split_idx = int(0.8 * len(query_log))
        training_data[i] = query_log[:split_idx]
        test_data[i] = query_log[split_idx:]

        queries_[i] = [q['Parse']['TopicEntityMid'] for q in training_data[i]]

        print(f"Processed snapshot {i}: {file_name} in {time() - start:.2f}s")

    # print("Preparing weights for test queries...")
    # test_weights = {}
    # for t, log in test_data.items():
    #     counts = {}
    #     for q in log:
    #         mid = q['Parse']['TopicEntityMid']
    #         counts[mid] = counts.get(mid, 0) + 1
    #     total = sum(counts.values())
    #     weights = {k: v / total for k, v in counts.items()}
    #     test_weights[t] = weights

    # Example: simulate top-k node selection (this should be replaced with actual method)
    top_k_nodes_dict = {}
    for t, G in dynagraph.items():
        node_scores = {n: G.degree(n) for n in G.nodes()}
        sorted_nodes = sorted(node_scores.items(), key=lambda x: x[1], reverse=True)
        top_k_nodes_dict[t] = dict(sorted_nodes[:50])  # top-50 by degree

    # Run evaluation on the summaries
    print("Evaluating summary graphs...")
    K=100
    changes_over_time, random_walks, _, _, top_k_cumsum_walks, weights= qadgosis.generate_top_k_summary(num_walks = 100, dynamic_graph=dynagraph , queries=queries_, c= 2, epsilon = 0.20, k=K)

    triples_no = process_summary_graph(top_k_cumsum_walks, graphs, label="Cumsum Walks", weights=weights, test_data=test_data)
    print(triples_no)
    # Placeholder: evaluate using different summary methods
    answer_queries_in_log(graphs, triples_no, training_data, test_data, method=["glimpse"], weights=weights)
