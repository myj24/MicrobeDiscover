import torch
import torch.nn as nn
import torch.optim as optim
from transformers import BertModel
from process_graph import graph_from_neo4j
import networkx as nx
import numpy as np
import itertools
from sklearn.model_selection import train_test_split
import random

def batch_encode_bert(model, node_features, batch_size):
    outputs = []
    for i in range(0, len(node_features), batch_size):
        batch = node_features[i:i + batch_size]
        batch = batch.unsqueeze(1)
        batch = batch.to(model.device)  # Ensure batch is on the same device as model
        bert_output = model.bert(inputs_embeds=batch).last_hidden_state
        outputs.append(bert_output.squeeze(1).cpu())  # Detach to CPU to save GPU memory
    return torch.cat(outputs, dim=0).to(model.device)


class BERTNodeEmbedding(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(BERTNodeEmbedding, self).__init__()
        self.bert = BertModel.from_pretrained("bert")
        self.fc = nn.Linear(self.bert.config.hidden_size, output_dim)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, x):
        # Assuming x is (num_nodes, input_dim)
        x = self.fc(x)  # Apply linear layer and remove sequence dimension
        return x


def custom_score(feature1, feature2):
    distance = torch.linalg.norm(feature1 - feature2)
    similarity_score = torch.reciprocal(1 + distance)
    similarity_score = torch.where(
        torch.isinf(similarity_score) | torch.isnan(similarity_score),
        torch.zeros_like(similarity_score),
        similarity_score
    )
    return similarity_score


def normalize_scores(scores):
    scores_tensor = torch.stack(scores)
    min_score = torch.min(scores_tensor)
    max_score = torch.max(scores_tensor)
    normalized = (scores_tensor - min_score) / (max_score - min_score + 1e-10)
    epsilon = 1e-10
    scaled = normalized * (1 - 2 * epsilon) + epsilon
    return scaled


def ranking_loss(scores, labels):
    labels = labels.to(scores.device)
    exp_scores = torch.exp(scores)
    numerator = torch.sum(exp_scores * labels)
    denominator = torch.sum(exp_scores)
    loss_fn = -torch.mean(torch.log(numerator / denominator))
    return loss_fn


def evaluate_model(model, node_features, eval_dict, candidate_mapping, candidate_entities, eval_name):
    if eval_name == "Train":
        model.train()
        out = model(node_features)
        MRR_list = []
        loss_fn = 0
        total_train_dict = {}
        for key_item in eval_dict:
            total_train_dict[key_item] = list(set(eval_dict[key_item]))
        total_pairs = sum(len(v) for v in total_train_dict.values())
        for material_item in eval_dict:
            material_feature = out[material_item].reshape(1, -1)
            scores = []
            for microorganism_item in candidate_entities:
                microorganism_feature = out[microorganism_item].reshape(1, -1)
                similarity_score = custom_score(material_feature, microorganism_feature)
                scores.append(similarity_score)
            normalized_scores = normalize_scores(scores)
            mrr_scores_tensor = normalized_scores
            sorted_indices = torch.sort(mrr_scores_tensor, dim=0, descending=True)
            sorted_indices = sorted_indices[1].squeeze()
            candidate_microorganisms = eval_dict[material_item]
            label_list = [0] * len(sorted_indices)
            label_tensor = torch.tensor(label_list, dtype=torch.float, device=mrr_scores_tensor.device)
            for microbe in candidate_microorganisms:
                candidate_idx = candidate_mapping[microbe]
                label_tensor[candidate_idx - 1] = 1
                rank = torch.where(sorted_indices == candidate_idx)[0].item() + 1
                MRR_list.append(1 / rank if rank != 0 else 0)
            loss_fn += ranking_loss(mrr_scores_tensor, label_tensor)
        return loss_fn
    if eval_name == "Test":
        model.eval()
        with torch.no_grad():
            out = model(node_features)
            MRR_list = []
            hits = {5: 0, 10: 0, 20: 0}
            total_test_dict = {}
            for key_item in eval_dict:
                total_test_dict[key_item] = list(set(eval_dict[key_item]))
            total_pairs = sum(len(v) for v in total_test_dict.values())
            for material_item in eval_dict:
                material_feature = out[material_item].reshape(1, -1)
                mrr_scores = []
                for microorganism_item in candidate_mapping:
                    microorganism_feature = out[microorganism_item].reshape(1, -1)
                    similarity_score = custom_score(material_feature, microorganism_feature)
                    mrr_scores.append(similarity_score)
                mrr_scores_tensor = torch.tensor(mrr_scores, requires_grad=True)
                sorted_indices = torch.argsort(mrr_scores_tensor, descending=True)
                candidate_microorganisms = eval_dict[material_item]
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
            return avg_mrr, hits_5_rate, hits_10_rate, hits_20_rate


if __name__ == "__main__":
    # 设置随机种子保证可复现性
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载知识图谱
    knowledge_graph = graph_from_neo4j()

    # 节点处理
    nodes_a = [n for n, d in knowledge_graph.nodes(data=True) if d["labels"][0] == "material"]
    node_ids = [node[0] for node in knowledge_graph.nodes(data=True)]
    id_mapping = {node_id: i for i, node_id in enumerate(node_ids)}
    num_nodes = len(node_ids)

    # 边处理（虽然原代码定义了但未使用，保留以保证完整性）
    edge_index_list = []
    for edge in knowledge_graph.edges(data=True):
        src_id = id_mapping[edge[0]]
        dst_id = id_mapping[edge[1]]
        edge_index_list.append([src_id, dst_id])
    edge_index_tensor = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous().to(device)

    # 初始化数据列表
    train_id_list = []
    train_name_list = []
    test_id_list = []
    test_name_list = []

    # 遍历节点收集训练/测试数据
    for node_a in nodes_a:
        ego_subgraph = nx.ego_graph(knowledge_graph, node_a, radius=2)
        for node_b in ego_subgraph.nodes():
            # 测试集：2019年后的合成方法
            if knowledge_graph.nodes[node_b]["labels"][0] == "synthesis_method" and int(
                    knowledge_graph.nodes[node_b]["properties"]["year"]) > 2019:
                ego_subgraph_b = nx.ego_graph(knowledge_graph, node_b, radius=1)
                for node_c in ego_subgraph_b.nodes():
                    if knowledge_graph.nodes[node_c]["labels"][0] == "microorganism":
                        name_a = knowledge_graph.nodes[node_a]["properties"]["name"]
                        name_c = knowledge_graph.nodes[node_c]["properties"]["name"]
                        test_id_list.append((node_a, node_c))
                        test_name_list.append((name_a, name_c))
            # 训练集：2019年及之前的合成方法
            if knowledge_graph.nodes[node_b]["labels"][0] == "synthesis_method" and int(
                    knowledge_graph.nodes[node_b]["properties"]["year"]) <= 2019:
                ego_subgraph_b = nx.ego_graph(knowledge_graph, node_b, radius=1)
                for node_c in ego_subgraph_b.nodes():
                    if knowledge_graph.nodes[node_c]["labels"][0] == "microorganism":
                        name_a = knowledge_graph.nodes[node_a]["properties"]["name"]
                        name_c = knowledge_graph.nodes[node_c]["properties"]["name"]
                        train_id_list.append((node_a, node_c))
                        train_name_list.append((name_a, name_c))

    # 从训练集中划分验证集（8:2比例）
    # 按material节点分组划分，保证每个material的样本都有训练和验证数据
    train_groups = {}
    for item in train_id_list:
        key = item[0]
        if key not in train_groups:
            train_groups[key] = []
        train_groups[key].append(item)

    # 划分训练和验证数据
    final_train_id_list = []
    valid_id_list = []
    for key, items in train_groups.items():
        if len(items) <= 1:
            # 样本数<=1时全部放入训练集
            final_train_id_list.extend(items)
        else:
            # 按8:2比例划分
            train_items, valid_items = train_test_split(
                items, test_size=0.2, random_state=42
            )
            final_train_id_list.extend(train_items)
            valid_id_list.extend(valid_items)

    print(f"原始训练集样本数: {len(train_id_list)}")
    print(f"划分后训练集样本数: {len(final_train_id_list)}")
    print(f"验证集样本数: {len(valid_id_list)}")
    print(f"测试集样本数: {len(test_id_list)}")


    # 构建数据字典（转换为id_mapping后的索引）
    def build_data_dict(id_list, id_mapping):
        data_dict = {}
        for item in id_list:
            key, value = item
            mapped_key = id_mapping[key]
            mapped_value = id_mapping[value]
            if mapped_key in data_dict:
                data_dict[mapped_key].append(mapped_value)
            else:
                data_dict[mapped_key] = [mapped_value]
        return data_dict


    train_dict = build_data_dict(final_train_id_list, id_mapping)
    valid_dict = build_data_dict(valid_id_list, id_mapping)
    test_dict = build_data_dict(test_id_list, id_mapping)

    # 候选实体处理
    test_candidate_entities = list(set(itertools.chain(*test_dict.values())))
    candidate_entities = []
    for node, data in knowledge_graph.nodes(data=True):
        if data["properties"]["defineName"] == 'microorganism':
            mapping_id = id_mapping[node]
            candidate_entities.append(mapping_id)

    # 实体映射
    candidate_mapping = {entity: idx for idx, entity in enumerate(candidate_entities, start=0)}
    valid_candidate = {entity: idx for idx, entity in enumerate(candidate_entities, start=0)}  # 验证集使用全部候选实体
    test_candidate = {entity: idx for idx, entity in enumerate(test_candidate_entities, start=0)}  # 修正拼写错误

    # 模型初始化
    input_dim = 768
    output_dim = 768
    node_features_array = torch.randn((num_nodes, input_dim)).to(device)
    model = BERTNodeEmbedding(input_dim=input_dim, output_dim=output_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # 训练参数设置
    max_epoch = 50  # 最大训练轮数
    early_stop = 4  # 早停轮数（连续4轮验证集hits@20无提升则停止）
    eval_interval = 1  # 每轮都评估（可根据需要调整）

    # 早停相关变量
    best_valid_hits20 = 0.0
    no_improve_epoch = 0
    best_model_state = None

    print("\n开始训练")
    for epoch in range(1, max_epoch + 1):
        # 训练阶段
        model.train()
        optimizer.zero_grad()
        train_loss = evaluate_model(
            model, node_features_array, train_dict,
            candidate_mapping, candidate_entities, "Train"
        )
        train_loss.backward()
        optimizer.step()

        # 打印训练损失
        print(f"\nEpoch {epoch:03d} | Train Loss: {train_loss:.6f}")

        # 评估阶段（每轮都评估）
        model.eval()
        with torch.no_grad():
            # 训练集评估
            train_mrr, train_hits5, train_hits10, train_hits20 = evaluate_model(
                model, node_features_array, train_dict,
                candidate_mapping, candidate_entities, "Train"
            )

            # 验证集评估（用于早停）
            valid_mrr, valid_hits5, valid_hits10, valid_hits20 = evaluate_model(
                model, node_features_array, valid_dict,
                valid_candidate, candidate_entities, "Valid"
            )

            # 测试集评估（仅监控，不用于早停）
            test_mrr, test_hits5, test_hits10, test_hits20 = evaluate_model(
                model, node_features_array, test_dict,
                test_candidate, candidate_entities, "Test"
            )

        # 打印评估结果
        print(
            f"Train | MRR: {train_mrr:.4f} | hits@5: {train_hits5:.4f} | hits@10: {train_hits10:.4f} | hits@20: {train_hits20:.4f}")
        print(
            f"Valid | MRR: {valid_mrr:.4f} | hits@5: {valid_hits5:.4f} | hits@10: {valid_hits10:.4f} | hits@20: {valid_hits20:.4f}")
        print(
            f"Test  | MRR: {test_mrr:.4f} | hits@5: {test_hits5:.4f} | hits@10: {test_hits10:.4f} | hits@20: {test_hits20:.4f}")

        # 早停逻辑（基于验证集hits@20）
        if valid_hits20 > best_valid_hits20:
            best_valid_hits20 = valid_hits20
            no_improve_epoch = 0
            # 保存最优模型参数
            best_model_state = model.state_dict()
            print(f"更新最优验证集hits@20: {best_valid_hits20:.4f}")
        else:
            no_improve_epoch += 1
            print(f"连续{no_improve_epoch}轮验证集hits@20无提升，当前最优: {best_valid_hits20:.4f}")

            # 检查是否触发早停
            if no_improve_epoch >= early_stop:
                print(f"连续{early_stop}轮验证集hits@20无提升，触发早停，停止训练")
                break

    # 加载最优模型并进行最终测试
    print("\n===== 最终评估 =====")
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("加载最优模型参数")

    model.eval()
    with torch.no_grad():
        # 最终评估所有数据集
        final_train_mrr, final_train_hits5, final_train_hits10, final_train_hits20 = evaluate_model(
            model, node_features_array, train_dict,
            candidate_mapping, candidate_entities, "Train"
        )

        final_valid_mrr, final_valid_hits5, final_valid_hits10, final_valid_hits20 = evaluate_model(
            model, node_features_array, valid_dict,
            valid_candidate, candidate_entities, "Valid"
        )

        final_test_mrr, final_test_hits5, final_test_hits10, final_test_hits20 = evaluate_model(
            model, node_features_array, test_dict,
            test_candidate, candidate_entities, "Test"
        )

    # 打印最终结果
    print(
        f"\n最终训练集结果 | MRR: {final_train_mrr:.4f} | hits@5: {final_train_hits5:.4f} | hits@10: {final_train_hits10:.4f} | hits@20: {final_train_hits20:.4f}")
    print(
        f"最终验证集结果 | MRR: {final_valid_mrr:.4f} | hits@5: {final_valid_hits5:.4f} | hits@10: {final_valid_hits10:.4f} | hits@20: {final_valid_hits20:.4f}")
    print(
        f"最终测试集结果 | MRR: {final_test_mrr:.4f} | hits@5: {final_test_hits5:.4f} | hits@10: {final_test_hits10:.4f} | hits@20: {final_test_hits20:.4f}")
    print(f"\n最优验证集hits@20: {best_valid_hits20:.4f}")
