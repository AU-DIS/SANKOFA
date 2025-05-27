import itertools
import argparse
import random
import logging
import json
import pdb
import numpy as np

from src.path import DBPEDIA_DATA_DIR, YAGO_DATA_DIR, METAQA_DATA_DIR, METAQA_DATA_DIR_ABLATION, ENCODING
import os
from itertools import chain
import networkx as nx
import src.qadgosis.main  as qadgosis
#import src.qadgosis.walks  as walks
import random
import numpy as np
import scipy.sparse as sp
from src.base import KnowledgeGraph
from time import time
import pandas as pd

from src.base import YAGO, DBPedia, Freebase, MetaQA
from src.user import query_log_by_mids, query_log_by_topics
from src.glimpse import SummaryMethod, GLIMPSE
from src.metrics import total_query_log_metrics, average_query_log_metrics
DETAILED_LOGGING = True
DETAILED_PRINTING = False




METHODS = { 
    'glimpse': SummaryMethod(GLIMPSE, 'GLIMPSE'),
    #'glimpse-2': SummaryMethod(GLIMPSE, 'GLIMPSE-2', power=2),
    #'mc': SummaryMethod(QADGOSIS, 'MC')
}


class SummaryGraph_(KnowledgeGraph):
    def __init__(self, KG, top_k_nodes):
        """
        Constructs a summary of the knowledge graph based on top-k nodes.

        :param KG: KnowledgeGraph instance (the full KG)
        :param top_k_nodes: List of important nodes (entities) to include in the summary
        """
        super().__init__()
        self.parent_ = KG  
        self.top_k_nodes = set(top_k_nodes)  
        self.build_summary()

    def build_summary(self):
        """
        Builds the summary graph by adding triples that involve top-k nodes.
        """
        for e1 in self.top_k_nodes:
            if e1 not in self.parent().entity_id_:
                continue  # Skip nodes that are not in the original KG

         #infer forward relations by checking all triples in KG
            if e1 in self.parent().triples_:
                for r, neighbors in self.parent().triples_[e1].items():
                    for e2 in neighbors:
                        if e2 in self.top_k_nodes:  
                            self.add_triple((e1, r, e2))

            # Infer backward relations by checking all triples in KG
            for e2, rel_dict in self.parent().triples_.items():
                for r, neighbors in rel_dict.items():
                    if e1 in neighbors and e2 in self.top_k_nodes: 
                        self.add_triple((e2, r, e1))

    def parent(self):
        return self.parent_

    def add_random_triple(self):
        """ Adds a random triple from the parent KG to the summary """
        e1 = random.choice(list(self.parent().triples_.keys()))
        r = random.choice(list(self.parent().triples_[e1].keys()))
        e2 = random.choice(list(self.parent().triples_[e1][r]))

        self.add_triple((e1, r, e2))



import random

class SummaryGraph(KnowledgeGraph):
    def __init__(self, KG, top_k_nodes, max_triples=None):
        """
        Constructs a summary of the knowledge graph based on top-k nodes.

        :param KG: KnowledgeGraph instance (the full KG)
        :param top_k_nodes: List of important nodes (entities) to include in the summary
        :param max_triples: Maximum number of triples to include in the summary (optional)
        """
        super().__init__()
        self.parent_ = KG  
        self.top_k_nodes = set(top_k_nodes)  
        self.max_triples = max_triples  # Limit on the number of triples
        self.triple_count = 0  # Counter for added triples
        self.triples_set = set()  # To track added triples and avoid duplicates
        self.build_summary()

    def build_summary(self):
        """
        Builds the summary graph by adding triples that involve top-k nodes.
        Stops adding triples once the max_triples limit is reached.
        If the required size is not achieved, adds related random triples as a fallback.
        """
        # First pass: Add triples involving top-k nodes
        for e1 in self.top_k_nodes:
            if self.max_triples and self.triple_count >= self.max_triples:
                break

            if e1 not in self.parent().entity_id_:
                continue

            # Forward triples
            if e1 in self.parent().triples_:
                for r, neighbors in self.parent().triples_[e1].items():
                    for e2 in neighbors:
                        if e2 in self.top_k_nodes:
                            self._try_add_triple((e1, r, e2))
                            if self._limit_reached(): return

            # Backward triples
            for e2, rel_dict in self.parent().triples_.items():
                for r, neighbors in rel_dict.items():
                    if e1 in neighbors and e2 in self.top_k_nodes:
                        self._try_add_triple((e2, r, e1))
                        if self._limit_reached(): return

        # Second pass: Fallback to add related random triples
        if self.max_triples and self.triple_count < self.max_triples:
            print(f"Adding related random triples to reach the required size of {self.max_triples}.")
            attempts = 0
            while self.triple_count < self.max_triples and attempts < 10 * self.max_triples:
                self.add_related_random_triple()
                attempts += 1  # prevent infinite loops in sparse graphs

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
        """
        Adds a random triple from the parent KG that is related to the top-k nodes.
        """
        if self._limit_reached():
            return

        e1 = random.choice(list(self.top_k_nodes))

        # Try forward
        if e1 in self.parent().triples_:
            r_list = list(self.parent().triples_[e1].keys())
            if r_list:
                r = random.choice(r_list)
                e2_list = list(self.parent().triples_[e1][r])
                if e2_list:
                    e2 = random.choice(e2_list)
                    self._try_add_triple((e1, r, e2))
                    return

        # Try backward
        for e2, rel_dict in self.parent().triples_.items():
            for r, neighbors in rel_dict.items():
                if e1 in neighbors:
                    self._try_add_triple((e2, r, e1))
                    return


class SummaryGraph__(KnowledgeGraph):
    def __init__(self, KG, top_k_nodes, max_triples=None):
        """
        Constructs a summary of the knowledge graph based on top-k nodes.

        :param KG: KnowledgeGraph instance (the full KG)
        :param top_k_nodes: List of important nodes (entities) to include in the summary
        :param max_triples: Maximum number of triples to include in the summary (optional)
        """
        super().__init__()
        self.parent_ = KG  
        self.top_k_nodes = set(top_k_nodes)  
        self.max_triples = max_triples  # Limit on the number of triples
        self.triple_count = 0  # Counter for added triples
        self.build_summary()

    def build_summary(self):
        """
        Builds the summary graph by adding triples that involve top-k nodes.
        Stops adding triples once the max_triples limit is reached.
        If the required size is not achieved, adds related random triples as a fallback.
        """
        # First pass: Add triples involving top-k nodes
        for e1 in self.top_k_nodes:
            if self.max_triples and self.triple_count >= self.max_triples:
                break  # Stop if the limit is reached

            if e1 not in self.parent().entity_id_:
                continue  # Skip nodes that are not in the original KG

            # Infer forward relations by checking all triples in KG
            if e1 in self.parent().triples_:
                for r, neighbors in self.parent().triples_[e1].items():
                    for e2 in neighbors:
                        if e2 in self.top_k_nodes:
                            self.add_triple((e1, r, e2))
                            self.triple_count += 1
                            if self.max_triples and self.triple_count >= self.max_triples:
                                return  # Stop if the limit is reached

            # Infer backward relations by checking all triples in KG
            for e2, rel_dict in self.parent().triples_.items():
                for r, neighbors in rel_dict.items():
                    if e1 in neighbors and e2 in self.top_k_nodes:
                        self.add_triple((e2, r, e1))
                        self.triple_count += 1
                        if self.max_triples and self.triple_count >= self.max_triples:
                            return  # Stop if the limit is reached

        # Second pass: Add related random triples if the required size is not achieved
        if self.max_triples and self.triple_count < self.max_triples:
            print(f"Adding related random triples to reach the required size of {self.max_triples}.")
            while self.triple_count < self.max_triples:
                self.add_related_random_triple()

    def parent(self):
        return self.parent_

    def add_related_random_triple(self):
        """
        Adds a random triple from the parent KG that is related to the top-k nodes.
        """
        if self.max_triples and self.triple_count >= self.max_triples:
            return  # Do not add more triples if the limit is reached

        # Select a random node from the top-k nodes
        e1 = random.choice(list(self.top_k_nodes))

        # Check if the node has outgoing triples in the parent KG
        if e1 in self.parent().triples_:
            r = random.choice(list(self.parent().triples_[e1].keys()))
            e2 = random.choice(list(self.parent().triples_[e1][r]))
            self.add_triple((e1, r, e2))
            self.triple_count += 1
            return

        # Check if the node has incoming triples in the parent KG
        for e2, rel_dict in self.parent().triples_.items():
            for r, neighbors in rel_dict.items():
                if e1 in neighbors:
                    self.add_triple((e2, r, e1))
                    self.triple_count += 1
                    return




dynagraph = {}
queries_ = dict()
graphs = dict()
logs =dict()
triples_no_mc = dict()
triples_no_pr = dict()
test_data = dict()
training_data = dict()

dbpedia_dir = '../PKG_EXP/DBpedia/dbpedia_subgraphs_int'
for i, file_name in enumerate(sorted(os.listdir(dbpedia_dir))):
    time_start = time()
    graph = os.path.join(dbpedia_dir, file_name)            
    KG = DBPedia(rdf_gz=graph)
    #K = int(0.0001 * KG.number_of_triples())

    KG.load()
    directed_graph = nx.DiGraph()

    edges = KG.triples()
    for s, p, o in edges:
        directed_graph.add_edge(s, o, predicate=p)

        directed_graph[s][o]['weight'] = 0.01

    dynagraph[i] = directed_graph
    user = 1
    KG.update_user(user)
    graphs[i] = KG

    topic_mids = random.sample(list(KG.triples_.keys()), k=5)
    query_log = query_log_by_mids(
            KG, topic_mids, 200, topic_dist=np.ones(len(topic_mids))/len(topic_mids),
            shuffle=True,
            random_query_prob=0)
    logs[i] = query_log

    #random.shuffle(query_log)

    len_logs = len(query_log)
    train_size = int(0.8* len_logs)  

    # Split into training and test sets
    training_set = query_log[:train_size]
    test_set = query_log[train_size:]

    query = [item['Parse']['TopicEntityMid'] for item in training_set]

    queries_[i] = query
    test_data[i] = test_set
    training_data[i] = training_set


    time_end = time()
    print(f"Time taken for processing {file_name}: {time_end - time_start} seconds")


#top_k_power_nx = qadgosis.pagerank(dynamic_graph = dynagraph, queries = queries_, k=K)

def sliding_window(window_size = 2, training_set = test_set, summary= None, i= None, test_weights = None):
    data = []
    timesteps = sorted(training_set.keys())
    for j in range(len(timesteps) - window_size + 1):  # Ensures we don't go out of bounds
           
        t1, t2 = timesteps[j : j + window_size]
        if t2 <= i and i != 0:
            t1_weight = test_weights[t1]
            t2_weight = test_weights[t2]

            data_t1 = np.random.choice(training_set[t1], size=int(len(training_set[t1]) * t1_weight), replace=False)
            data_t2 = np.random.choice(training_set[t2], size=int(len(training_set[t2]) * t2_weight), replace=False)
            print("lengths",len(data_t1), len(data_t2))

            combined_data = np.concatenate((data_t1, data_t2))#data_t1 + data_t2 

        
            total_F1, total_precision, total_recall = total_query_log_metrics(summary, combined_data)
            #avg_F1, avg_precision, avg_recall = average_query_log_metrics(summary, combined_data)

      
            data.append({
                "Timestep Window": f"{t1}-{t2}",
                "Total F1": total_F1,
 
        })
    df = pd.DataFrame(data)
    return df



def process_summary_graph(top_k_nodes_dict, graphs, label, weights):
    triples_no = {}
    future = []
    for key in top_k_nodes_dict.keys() & graphs.keys() & weights.keys():
        KG = graphs[key]
        top_k_nodes = top_k_nodes_dict[key]

    # Create a summary graph
        time_start = time()
        S = SummaryGraph(KG, top_k_nodes.keys(), max_triples=200)
        time_end = time()
        print(f"Time taken for processing summary {key}: {time_end - time_start} seconds")

        print(f"\n[{label}] Processing timestap: {key}")
        print("top_k", len(top_k_nodes.keys()))
        print("triples", len(S.__dict__['triples_'].keys()))
        print("triples", (S.__dict__['number_of_triples_']))
        
        
        triples_no[key] = S.__dict__['triple_count'] 

        # Merge logs
        #keys = list(test_data.keys())
 #       target_index = keys.index(key)
 #       merged_logs = [test_data[key] for key in keys[:target_index + 1]]
 #       merged_logs = list(chain.from_iterable(value if isinstance(value, list) else [value] for value in merged_logs))
        #print(merged_logs)
        log = test_data[key]

        # Compute metrics
        print("future queries")
        total_F1, total_precision, total_recall = total_query_log_metrics(S, log)
        avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, log)
        future.append({
            "Timestep": key,
            "Total F1": total_F1,

        })


        # Logging
        if DETAILED_LOGGING:
            logging.info(f"\t  [{label}] Total F1/precision/recall: {total_F1:.2f}/{total_precision:.2f}/{total_recall:.2f}")
            logging.info(f"\t  [{label}] Average F1/precision/recall: {avg_F1:.2f}/{avg_precision:.2f}/{avg_recall:.2f}")

        #print(total_F1, total_precision, total_recall)
        #print(avg_F1, avg_precision, avg_recall)
        test_weights = weights[key] 
        print("test weights", test_weights)
        df = sliding_window(window_size = 2, training_set=test_data, summary = S, i=key, test_weights = test_weights)
        print(df)


        # timesteps = sorted(training_data.keys())

        # window_size = 2
 
        # for i in range(len(timesteps) - window_size + 1):  # Ensures we don't go out of bounds
        #     t1, t2 = timesteps[i : i + window_size]
        #     if t2 <= key and key != 0:
        #         print(f"Processing window: Timestep {t1} → Timestep {t2}")
            
        #         data_t1 = training_data[t1]
        #         data_t2 = training_data[t2]

        #         combined_data = data_t1 + data_t2 
        #         print(len(combined_data))

        # total_F1, total_precision, total_recall = total_query_log_metrics(S, combined_data)
        # avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, combined_data)


        #     # Logging
        # if DETAILED_LOGGING:
        #     logging.info(f"\t  [{label}] Total F1/precision/recall: {total_F1:.2f}/{total_precision:.2f}/{total_recall:.2f}")
        #     logging.info(f"\t  [{label}] Average F1/precision/recall: {avg_F1:.2f}/{avg_precision:.2f}/{avg_recall:.2f}")

        # print(total_F1, total_precision, total_recall)
        # print(avg_F1, avg_precision, avg_recall)
    print(pd.DataFrame(future))
    print(f"\n[{label}] triples_no:", triples_no)
    return triples_no




def answer_queries_in_log(graphs, triples_no_mc, training_set, test_set, method, weights):#, acc_list_glimpse, acc_list_apex_n, acc_list_apex, acc_list_pr, update_time_list_glimpse, update_time_apex_n, update_time_apex, update_time_pr, test_size=0.5, query_num_per_test=1):
    """
    :param KG: KnowledgeGraph
    :param K: summary constraint
    :param query_log: list of dict
    :param summary_methods: summarization methods to use
    :param test_size: percent of queries to hold out for testing
    """

    #for summary_method in summary_methods:
    #    logging.info('\t---Summarizing with {}---'.format(summary_method.name()))
    #summary_method = METHODS[method]
    print("method", method)
    future = []

    summary_methods = [METHODS[name] for name in method]
    for summary_method in summary_methods:
        if summary_method.name_[0:7] == 'GLIMPSE':

            for i in graphs.keys() & triples_no_mc.keys() & weights.keys():
                KG = graphs[i]
                K = triples_no_mc[i]

                update_time_list = []
                acc_list = []

                if i == 0 :
                    if DETAILED_LOGGING:
                        logging.info('Summarizing for query: {}'.format(i))
                        print("Summarizing for query: ", i)

                    t0 = time()
                    #print(training_set[i])
                    S = summary_method(KG, K, training_set[i]) 
                    print((S.__dict__['number_of_triples_']))

                    runtime = time() - t0
                    print("runtime: ", runtime)
                    update_time_list.append(runtime)



                    total_F1, total_precision, total_recall = total_query_log_metrics(S, test_set[i])
                    if DETAILED_LOGGING:
                        logging.info('\t  Total F1/precision/recall')
                        logging.info('\t    {:.2f}/{:.2f}/{:.2f}'.format(
                            total_F1, total_precision, total_recall))

                    avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, test_set[i])
                    if DETAILED_LOGGING:
                        logging.info('\t  Average F1/precision/recall')
                        logging.info('\t    {:.2f}/{:.2f}/{:.2f}'.format(
                            avg_F1, avg_precision, avg_recall))
                    print(total_F1, total_precision, total_recall)
                    print(avg_F1, avg_precision, avg_recall)
                    
                    future.append({
                        "Timestep": i,
                        "Total F1": total_F1,

                    })

                
                else:
                    if DETAILED_LOGGING:
                        logging.info('Re-summarizing for query: {}'.format(i))
                        print("Re-summarizing for query: ", i)

                    t0 = time()
                    

                    def flatten_list(nested_list):
                        """ Recursively flattens a nested list """
                        for item in nested_list:
                            if isinstance(item, list):
                                yield from flatten_list(item)
                            else:
                                yield item
                    

                    keys = list(training_set.keys())
                    target_index = keys.index(i)
                    previous_timestep = keys[target_index - 1]  # i-1
                    current_timestep = keys[target_index]  # Get i

                    merged_logs = [training_set[previous_timestep], training_set[current_timestep]]


                    #merged_logs = [training_set[key] for key in keys[:target_index + 1]]
                    merged_logs = list(flatten_list(merged_logs))

                    len(merged_logs)


                    S = summary_method(KG, K, merged_logs) 

                    runtime = time() - t0
                    print("runtime: ", runtime)
                    update_time_list.append(runtime)



                    print("future queries")
                    total_F1, total_precision, total_recall = total_query_log_metrics(S, test_set[i])
                    # if DETAILED_LOGGING:
                    #     logging.info('\t  Total F1/precision/recall')
                    #     logging.info('\t    {:.2f}/{:.2f}/{:.2f}'.format(
                    #         total_F1, total_precision, total_recall))

                    avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, test_set[i])
                    future.append({
                        "Timestep": i,
                        "Total F1": total_F1,

                    })
                    # if DETAILED_LOGGING:
                    #     logging.info('\t  Average F1/precision/recall')
                    #     logging.info('\t    {:.2f}/{:.2f}/{:.2f}'.format(
                    #         avg_F1, avg_precision, avg_recall))
                    
                    acc_list.append(avg_F1)
                    #print(total_F1, total_precision, total_recall)
                    #print(avg_F1, avg_precision, avg_recall)


                    test_weights = weights[i] 
                    print("test weights", test_weights)
                    df = sliding_window(window_size = 2, training_set=test_set, summary = S, i=i, test_weights=test_weights)
                    print(df)
                    # total_F1, total_precision, total_recall = total_query_log_metrics(S, combined_data)
                    # avg_F1, avg_precision, avg_recall = average_query_log_metrics(S, combined_data)


                    # print(total_F1, total_precision, total_recall)
                    # print(avg_F1, avg_precision, avg_recall)
    print(pd.DataFrame(future))
                    




# Process both top_k_cumsum_walks and top_k_power_nx
K=100
changes_over_time, random_walks, _, _, top_k_cumsum_walks, weights= qadgosis.generate_top_k_summary(num_walks = 100, dynamic_graph=dynagraph , queries=queries_, c= 2, epsilon = 0.20, k=K)
triples_no_mc = process_summary_graph(top_k_cumsum_walks, graphs, "Cumsum Walks", weights)
answer_queries_in_log(graphs, triples_no_mc, training_data, test_data, ['glimpse'], weights)
#triples_no_pr = process_summary_graph(top_k_power_nx, graphs, "Pagerank")
#print(weights)

































































