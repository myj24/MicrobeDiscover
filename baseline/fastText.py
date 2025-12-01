import torch
import torch.nn as nn
import torch.optim as optim
from process_graph import graph_from_neo4j
from fasttext import load_model
import networkx as nx
import numpy as np
import itertools
from sklearn.model_selection import train_test_split
import random

class FastTextNodeEmbedding(nn.Module):
    def __init__(self, embedding_dim, fasttext_model_path):
        super(FastTextNodeEmbedding, self).__init__()
        self.embedding_dim = embedding_dim
        self.fasttext = load_model(fasttext_model_path)
        self.embedding_matrix = None

    def load_pretrained_embeddings(self, vocab):
        embedding_vectors = []
        for word in vocab:
            embedding_vectors.append(self.fasttext.get_word_vector(word))
        self.embedding_matrix = nn.Embedding(len(vocab), self.embedding_dim)
        self.embedding_matrix.weight.data.copy_(
            torch.tensor(embedding_vectors, dtype=torch.float)
        )
        self.embedding_matrix.weight.requires_grad = False

    def forward(self, indices):
        return self.embedding_matrix(indices)


def custom_score(feature1, feature2):
    feature1 = torch.tensor(feature1, dtype=torch.float,
                            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    feature2 = torch.tensor(feature2, dtype=torch.float,
                            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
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
    random.seed(42)
    np.random.seed(42)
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

    # 构建文本字典用于Embedding
    texts = {}
    for node in knowledge_graph.nodes(data=True):
        if "defineName" not in node[1]["properties"]:
            continue
        node_type = node[1]["properties"]["defineName"]
        new_id = id_mapping[node[0]]
        node_name = node[1]["properties"]["name"]

        # 拼接mechanism字段（如果存在）
        if node_type in ["microorganism", "lineage"] and "mechanism" in node[1]["properties"]:
            node_mechanism = node[1]["properties"]["mechanism"]
            for item in [node_mechanism]:
                for value in item:
                    if isinstance(value, str):
                        node_name += value

        texts[new_id] = node_name

    # 收集训练/测试数据
    train_id_list = []
    train_name_list = []
    test_id_list = []
    test_name_list = []

    for node_a in nodes_a:
        ego_subgraph = nx.ego_graph(knowledge_graph, node_a, radius=2)
        for node_b in ego_subgraph.nodes():
            # 测试集：2019年后的合成方法
            if (knowledge_graph.nodes[node_b]["labels"][0] == "synthesis_method" and
                    int(knowledge_graph.nodes[node_b]["properties"]["year"]) > 2019):
                ego_subgraph_b = nx.ego_graph(knowledge_graph, node_b, radius=1)
                for node_c in ego_subgraph_b.nodes():
                    if knowledge_graph.nodes[node_c]["labels"][0] == "microorganism":
                        name_a = knowledge_graph.nodes[node_a]["properties"]["name"]
                        name_c = knowledge_graph.nodes[node_c]["properties"]["name"]
                        test_id_list.append((node_a, node_c))
                        test_name_list.append((name_a, name_c))

            # 训练集：2019年及之前的合成方法
            if (knowledge_graph.nodes[node_b]["labels"][0] == "synthesis_method" and
                    int(knowledge_graph.nodes[node_b]["properties"]["year"]) <= 2019):
                ego_subgraph_b = nx.ego_graph(knowledge_graph, node_b, radius=1)
                for node_c in ego_subgraph_b.nodes():
                    if knowledge_graph.nodes[node_c]["labels"][0] == "microorganism":
                        name_a = knowledge_graph.nodes[node_a]["properties"]["name"]
                        name_c = knowledge_graph.nodes[node_c]["properties"]["name"]
                        train_id_list.append((node_a, node_c))
                        train_name_list.append((name_a, name_c))

    # ======================== 1. 划分验证集 ========================
    # 按material节点分组划分，保证数据分布合理性
    train_groups = {}
    for item in train_id_list:
        key = item[0]
        if key not in train_groups:
            train_groups[key] = []
        train_groups[key].append(item)

    # 划分训练和验证数据（8:2比例）
    final_train_id_list = []
    valid_id_list = []
    for key, items in train_groups.items():
        if len(items) <= 1:
            # 样本数<=1时全部放入训练集
            final_train_id_list.extend(items)
        else:
            train_items, valid_items = train_test_split(
                items, test_size=0.2, random_state=42
            )
            final_train_id_list.extend(train_items)
            valid_id_list.extend(valid_items)

    print(f"原始训练集样本数: {len(train_id_list)}")
    print(f"划分后训练集样本数: {len(final_train_id_list)}")
    print(f"验证集样本数: {len(valid_id_list)}")
    print(f"测试集样本数: {len(test_id_list)}")


    # 构建数据字典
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
    material_list = []
    for node, data in knowledge_graph.nodes(data=True):
        if data["properties"]["defineName"] == 'microorganism':
            mapping_id = id_mapping[node]
            candidate_entities.append(mapping_id)
        if data["properties"]["defineName"] == 'material':
            mapping_id = id_mapping[node]
            material_list.append(mapping_id)

    # 实体映射
    candidate_mapping = {entity: idx for idx, entity in enumerate(candidate_entities, start=0)}
    valid_candidate = {entity: idx for idx, entity in enumerate(candidate_entities, start=0)}
    test_candidate = {entity: idx for idx, entity in enumerate(test_candidate_entities, start=0)}  # 修正拼写错误

    # ======================== 2. 初始化Embedding模型 ========================
    vocab = list(texts.values())
    embedding_dim = 300
    fasttext_model_path = 'E:\jetbrains\cc.en.300.bin'
    embedding_model = FastTextNodeEmbedding(embedding_dim, fasttext_model_path).to(device)
    embedding_model.load_pretrained_embeddings(vocab)


    # ======================== 3. 定义评估函数 ========================
    def evaluate_model(model, data_dict, candidate_mapping, candidate_entities, mode="Test"):
        """
        评估模型性能，返回MRR和hits@5/10/20
        """
        total_dict = {}
        for key_item in data_dict:
            total_dict[key_item] = list(set(data_dict[key_item]))
        total_pairs = len(total_dict)
        if total_pairs == 0:
            return 0.0, 0.0, 0.0, 0.0

        MRR_list = []
        hits = {5: 0, 10: 0, 20: 0}

        # 获取所有节点的embedding
        embeddings = {}
        model.eval()
        with torch.no_grad():
            for node_id in knowledge_graph.nodes:
                node_indices_temp = id_mapping[node_id]
                idx = torch.tensor([node_indices_temp]).to(device)
                embeddings[node_indices_temp] = model(idx).detach().cpu().numpy()

        # 计算评估指标
        for material_item in total_dict:
            if material_item not in embeddings:
                continue

            material_feature = embeddings[material_item]
            mrr_scores = []

            # 计算与所有候选微生物的相似度
            for microorganism_item in candidate_mapping:
                if microorganism_item not in embeddings:
                    mrr_scores.append(0.0)
                    continue
                microorganism_feature = embeddings[microorganism_item]
                similarity_score = custom_score(material_feature, microorganism_feature)
                mrr_scores.append(similarity_score)

            # 排序并计算排名
            mrr_scores_tensor = torch.tensor(mrr_scores, requires_grad=False)
            sorted_indices = torch.argsort(mrr_scores_tensor, descending=True)
            candidate_microorganisms = total_dict[material_item]

            is_positive = [False] * len(sorted_indices)
            for microbe in candidate_microorganisms:
                if microbe not in candidate_mapping:
                    continue

                candidate_idx = candidate_mapping[microbe]
                rank = torch.where(sorted_indices == candidate_idx)[0].item() + 1
                is_positive[rank - 1] = True

                # 更新Hits指标
                for k in [5, 10, 20]:
                    if rank <= k:
                        hits[k] += 1

                # 更新MRR
                MRR_list.append(1 / rank if rank != 0 else 0)

        # 计算平均指标
        avg_mrr = sum(MRR_list) / total_pairs if MRR_list else 0
        hits_5_rate = hits[5] / total_pairs if total_pairs > 0 else 0
        hits_10_rate = hits[10] / total_pairs if total_pairs > 0 else 0
        hits_20_rate = hits[20] / total_pairs if total_pairs > 0 else 0

        return avg_mrr, hits_5_rate, hits_10_rate, hits_20_rate


    # ======================== 4. 训练配置 ========================
    max_epoch = 50  # 最大训练轮数
    early_stop = 4  # 早停轮数（连续4轮验证集hits@20无提升）
    lr = 0.001  # 学习率
    optimizer = optim.Adam(embedding_model.parameters(), lr=lr)

    # 早停相关变量
    best_valid_hits20 = 0.0
    no_improve_epoch = 0
    best_model_state = None

    # ======================== 5. 训练循环 ========================
    print("\n开始训练...")
    for epoch in range(1, max_epoch + 1):
        # 训练阶段
        embedding_model.train()
        optimizer.zero_grad()

        # 简单的训练损失（可以根据实际需求修改）
        # 这里使用对比损失，最大化正样本相似度，最小化负样本相似度
        train_loss = 0.0
        loss_count = 0

        for material_item in train_dict:
            # 获取material的embedding
            idx_material = torch.tensor([material_item]).to(device)
            emb_material = embedding_model(idx_material)

            # 正样本（真实关联的微生物）
            positive_microbes = train_dict[material_item]
            for pos_microbe in positive_microbes:
                if pos_microbe not in candidate_mapping:
                    continue

                idx_pos = torch.tensor([pos_microbe]).to(device)
                emb_pos = embedding_model(idx_pos)

                # 负样本（随机选择非关联的微生物）
                negative_microbes = [m for m in candidate_entities if m not in positive_microbes]
                if negative_microbes:
                    neg_microbe = random.choice(negative_microbes)
                    idx_neg = torch.tensor([neg_microbe]).to(device)
                    emb_neg = embedding_model(idx_neg)

                    # 对比损失
                    pos_sim = custom_score(emb_material.detach().cpu().numpy(), emb_pos.detach().cpu().numpy())
                    neg_sim = custom_score(emb_material.detach().cpu().numpy(), emb_neg.detach().cpu().numpy())
                    loss = torch.max(torch.tensor(0.0), 1.0 - pos_sim + neg_sim)
                    train_loss += loss
                    loss_count += 1

        # 计算平均损失并反向传播
        if loss_count > 0:
            avg_train_loss = train_loss / loss_count
            avg_train_loss.backward()
            optimizer.step()
            print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.6f}")
        else:
            print(f"Epoch {epoch:03d} | No training samples")
            continue

        # 评估阶段
        embedding_model.eval()
        with torch.no_grad():
            # 训练集评估
            train_mrr, train_hits5, train_hits10, train_hits20 = evaluate_model(
                embedding_model, train_dict, candidate_mapping, candidate_entities, "Train"
            )

            # 验证集评估（用于早停）
            valid_mrr, valid_hits5, valid_hits10, valid_hits20 = evaluate_model(
                embedding_model, valid_dict, valid_candidate, candidate_entities, "Valid"
            )

            # 测试集评估（仅监控）
            test_mrr, test_hits5, test_hits10, test_hits20 = evaluate_model(
                embedding_model, test_dict, test_candidate, candidate_entities, "Test"
            )

        # 打印评估结果
        print(
            f"Train | MRR: {train_mrr:.4f} | hits@5: {train_hits5:.4f} | hits@10: {train_hits10:.4f} | hits@20: {train_hits20:.4f}")
        print(
            f"Valid | MRR: {valid_mrr:.4f} | hits@5: {valid_hits5:.4f} | hits@10: {valid_hits10:.4f} | hits@20: {valid_hits20:.4f}")
        print(
            f"Test  | MRR: {test_mrr:.4f} | hits@5: {test_hits5:.4f} | hits@10: {test_hits10:.4f} | hits@20: {test_hits20:.4f}")

        # 早停逻辑
        if valid_hits20 > best_valid_hits20:
            best_valid_hits20 = valid_hits20
            no_improve_epoch = 0
            # 保存最优模型
            best_model_state = embedding_model.state_dict()
            print(f"更新最优验证集hits@20: {best_valid_hits20:.4f}")
        else:
            no_improve_epoch += 1
            print(f"连续{no_improve_epoch}轮验证集hits@20无提升，当前最优: {best_valid_hits20:.4f}")

            # 触发早停
            if no_improve_epoch >= early_stop:
                print(f"连续{early_stop}轮验证集hits@20无提升，触发早停！")
                break

    # ======================== 6. 最终评估 ========================
    print("\n===== 最终评估结果 =====")
    # 加载最优模型
    if best_model_state is not None:
        embedding_model.load_state_dict(best_model_state)
        print("已加载最优模型参数")

    # 最终评估所有数据集
    embedding_model.eval()
    with torch.no_grad():
        final_train_mrr, final_train_hits5, final_train_hits10, final_train_hits20 = evaluate_model(
            embedding_model, train_dict, candidate_mapping, candidate_entities, "Train"
        )

        final_valid_mrr, final_valid_hits5, final_valid_hits10, final_valid_hits20 = evaluate_model(
            embedding_model, valid_dict, valid_candidate, candidate_entities, "Valid"
        )

        final_test_mrr, final_test_hits5, final_test_hits10, final_test_hits20 = evaluate_model(
            embedding_model, test_dict, test_candidate, candidate_entities, "Test"
        )

    # 打印最终结果
    print(
        f"\n【训练集】MRR: {final_train_mrr:.4f} | hits@5: {final_train_hits5:.4f} | hits@10: {final_train_hits10:.4f} | hits@20: {final_train_hits20:.4f}")
    print(
        f"【验证集】MRR: {final_valid_mrr:.4f} | hits@5: {final_valid_hits5:.4f} | hits@10: {final_valid_hits10:.4f} | hits@20: {final_valid_hits20:.4f}")
    print(
        f"【测试集】MRR: {final_test_mrr:.4f} | hits@5: {final_test_hits5:.4f} | hits@10: {final_test_hits10:.4f} | hits@20: {final_test_hits20:.4f}")
    print(f"\n最优验证集hits@20: {best_valid_hits20:.4f}")

