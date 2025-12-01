import torch
from gensim.models import Word2Vec
import networkx as nx
import numpy as np
from process_graph import graph_from_neo4j
import itertools


class Metapath2VecDataset:
    def __init__(self, graph, metapaths, walk_length, num_walks):
        self.graph = graph
        self.metapaths = metapaths
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.walks = self.generate_walks()
    def generate_walks(self):
        walks = []
        for metapath in self.metapaths:
            for _ in range(self.num_walks):
                for start_node in self.graph.nodes():
                    walk = self.random_walk(start_node, metapath)
                    if walk:
                        walks.append(walk)
        return walks
    def random_walk(self, start_node, metapath):
        walk = [start_node]
        current_node = start_node
        for target_type in metapath[1:]:
            neighbors = [
                n for n in self.graph.neighbors(current_node)
                if self.graph.nodes[n]['labels'][0] == target_type
            ]
            if not neighbors:
                return None
            current_node = np.random.choice(neighbors)
            walk.append(current_node)
        return walk

class Metapath2Vec:
    def __init__(self, walks, embedding_dim):
        self.walks = walks
        self.embedding_dim = embedding_dim
        self.model = Word2Vec(
            sentences=self.walks,
            vector_size=self.embedding_dim,
            window=5,
            min_count=1,
            sg=1,
            workers=4
        )
    def get_embedding(self, node):
        if int(node) < len(self.model.syn1neg):
            return self.model.wv[int(node)]
        else:
            return np.zeros(self.embedding_dim)

def custom_score(feature1, feature2):
    distance = np.linalg.norm(feature1 - feature2)
    similarity_score = 1 / (1 + distance)
    return similarity_score

if __name__ == "__main__":
    knowledge_graph = graph_from_neo4j()
    nodes_a = [n for n, d in knowledge_graph.nodes(data=True) if d["labels"][0] == "material"]
    node_ids = [node[0] for node in knowledge_graph.nodes(data=True)]
    id_mapping = {node_id: i for i, node_id in enumerate(node_ids)}
    metapaths = [
        ["microorganism", "synthesis_method", "material"],
        ["microorganism", "lineage"],
        ["material", "element"]
    ]
    dataset = Metapath2VecDataset(knowledge_graph, metapaths, walk_length=6, num_walks=3)
    embedding_dim = 128
    metapath2vec = Metapath2Vec(dataset.walks, embedding_dim)
    embeddings = {}
    for node_id in knowledge_graph.nodes:
        id_mapping_node_temp = id_mapping[node_id]
        embedding = metapath2vec.get_embedding(id_mapping_node_temp)
        embeddings[id_mapping_node_temp] = embedding
    train_id_list = []
    train_name_list = []
    test_id_list = []
    test_name_list = []
    for node_a in nodes_a:
        ego_subgraph = nx.ego_graph(knowledge_graph, node_a, radius=2)
        for node_b in ego_subgraph.nodes():
            if knowledge_graph.nodes[node_b]["labels"][0] == "synthesis_method" and int(knowledge_graph.nodes[node_b]["properties"]["year"]) > 2019:
                ego_subgraph_b = nx.ego_graph(knowledge_graph, node_b, radius=1)
                for node_c in ego_subgraph_b.nodes():
                    if knowledge_graph.nodes[node_c]["labels"][0] == "microorganism":
                        name_a = knowledge_graph.nodes[node_a]["properties"]["name"]
                        name_c = knowledge_graph.nodes[node_c]["properties"]["name"]
                        test_id_list.append((node_a, node_c))
                        test_name_list.append((name_a, name_c))
            if knowledge_graph.nodes[node_b]["labels"][0] == "synthesis_method" and int(knowledge_graph.nodes[node_b]["properties"]["year"]) <= 2019:
                ego_subgraph_b = nx.ego_graph(knowledge_graph, node_b, radius=1)
                for node_c in ego_subgraph_b.nodes():
                    if knowledge_graph.nodes[node_c]["labels"][0] == "microorganism":
                        name_a = knowledge_graph.nodes[node_a]["properties"]["name"]
                        name_c = knowledge_graph.nodes[node_c]["properties"]["name"]
                        train_id_list.append((node_a, node_c))
                        train_name_list.append((name_a, name_c))
    train_dict = {}
    test_dict = {}
    for item in train_id_list:
        key, value = item
        if id_mapping[key] in train_dict:
            train_dict[id_mapping[key]].append(id_mapping[value])
        else:
            train_dict[id_mapping[key]] = [id_mapping[value]]
    for item in test_id_list:
        key, value = item
        if id_mapping[key] in test_dict:
            test_dict[id_mapping[key]].append(id_mapping[value])
        else:
            test_dict[id_mapping[key]] = [id_mapping[value]]
    test_candidate_entities = list(set(itertools.chain(*test_dict.values())))
    candidate_entities = []
    material_list = []
    for node, data in knowledge_graph.nodes(data=True):
        if data["properties"]["defineName"] == 'microorganism':
            mapping_id = id_mapping[node]
            candidate_entities.append(mapping_id)
    candidate_mapping = {entity: idx for idx, entity in enumerate(candidate_entities, start=0)}
    test_condidate = {entity: idx for idx, entity in enumerate(test_candidate_entities, start=0)}
    total_test_dict = {}
    MRR_list = []
    hits = {5: 0, 10: 0, 20: 0}
    for key_item in test_dict:
        total_test_dict[key_item] = list(set(test_dict[key_item]))
    total_pairs = len(total_test_dict)
    for material_item in test_dict:
        material_feature = embeddings[material_item]
        mrr_scores = []
        for microorganism_item in candidate_mapping:
            microorganism_feature = embeddings[microorganism_item]
            similarity_score = custom_score(material_feature, microorganism_feature)
            mrr_scores.append(similarity_score)
        mrr_scores_tensor = torch.tensor(mrr_scores, requires_grad=True)
        sorted_indices = torch.argsort(mrr_scores_tensor, descending=True)
        candidate_microorganisms = test_dict[material_item]
        min_rank = float('inf')
        is_positive = [False] * len(sorted_indices)
        for microbe in candidate_microorganisms:
            candidate_idx = candidate_mapping[microbe]
            rank = torch.where(sorted_indices == candidate_idx)[0].item() + 1
            is_positive[rank - 1] = True
            min_rank = min(min_rank, rank)
            for k in [5, 10, 20]:
                if rank <= k + sum(is_positive[:rank]):
                    hits[k] += 1
            MRR_list.append(1 / rank if rank != 0 else 0)
    avg_mrr = sum(MRR_list) / len(MRR_list) if len(MRR_list) > 0 else 0
    hits_5_rate = hits[5] / total_pairs if total_pairs > 0 else 0
    hits_10_rate = hits[10] / total_pairs if total_pairs > 0 else 0
    hits_20_rate = hits[20] / total_pairs if total_pairs > 0 else 0
    print(f"Test: | MRR: {avg_mrr:.4f} | hits@5:{hits_5_rate:.4f} | hits@10:{hits_10_rate:.4f} | hits@20:{hits_20_rate:.4f}")


