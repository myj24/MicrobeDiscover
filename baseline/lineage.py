
import csv
import ast
import math
import pandas as pd
from neo4j import GraphDatabase
from kg.pick_up_information import name_to_url, pick_up_microorganism_information


def lineage_dict():

    df = pd.read_csv('../kg/strain_information.csv')

    dict1 = df.set_index('MicrobeName')['lineage'].to_dict()
    dict2 = df.set_index('MicrobeName')['LNGE_NAME'].to_dict()
    filtered_dict1 = {}
    for k, v in dict1.items():
        if not isinstance(v, float) or not math.isnan(v):
            filtered_dict1[k] = ast.literal_eval(v)[0]

    filtered_dict2 = {}
    for k, v in dict2.items():
        if not isinstance(v, float) or not math.isnan(v):
            filtered_dict2[k] = ast.literal_eval(v)

    filtered_dict1.update(filtered_dict2)
    return filtered_dict1


def lineage_name_edge():
    microbiota_mapping = lineage_dict()
    print(microbiota_mapping)
    lineage_names = []
    lineage_edges = []
    for microbe, species in microbiota_mapping.items():
        lineage_edges.append((microbe, species[-1]))
        for lineage_num in range(len(species)):
            lineage_names.append(species[lineage_num])
            if lineage_num != len(species) - 1:
                lineage_edges.append((species[lineage_num], species[lineage_num + 1]))

    sum = 0
    for edge in lineage_edges:
        sum += 1
        print(edge)
    print(sum)
    print(lineage_edges)
    return lineage_names, lineage_edges


def lineage_names_edges_to_csv():
    lineage_names, lineage_edges = lineage_name_edge()
    unique_names = list(set(lineage_names))
    unique_edges = list(set(lineage_edges))

    lineage_names_file = '../kg/lineage_names.csv'
    df = pd.DataFrame({'node': unique_names})
    df.to_csv(lineage_names_file, index=False)

    lineage_edges_file = '../new_data_process/lineage_edges.csv'
    with open(lineage_edges_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['node1', 'node2'])
        writer.writerows(unique_edges)
    print(f"边关系数据已写入 {lineage_edges_file}")


def find_same_rank():
    df = pd.read_csv('../kg/strain_information.csv')
    dict1 = df.set_index('MicrobeName')['rank'].to_dict()
    dict2 = df.set_index('MicrobeName')['RANK'].to_dict()
    dict1_without_nan = {key: value for key, value in dict1.items() if not (isinstance(value, float) and math.isnan(value))}
    dict2_without_nan = {key: value for key, value in dict2.items() if not (isinstance(value, float) and math.isnan(value))}
    dict1_without_nan.update(dict2_without_nan)
    species_list = []
    strain_list = []
    genus_list = []
    for key, value in dict1_without_nan.items():
        if value == 'species':
            species_list.append(key)
        elif value == 'strain':
            strain_list.append(key)
        elif value == 'genus':
            genus_list.append(key)
    return genus_list, species_list, strain_list


def connect_to_neo4j(url, username, password):
    try:
        driver = GraphDatabase.driver(url, auth=(username, password))
        return driver
    except Exception as e:
        print(f"Failed to connect to the database: {e}")
        return None


def run_query(driver, query_string):
    with driver.session() as session:
        result = session.run(query_string)
    return result


def delete_species():
    url = "bolt://10.0.87.16:7687"
    username = "neo4j"
    password = "12345678"
    driver = connect_to_neo4j(url, username, password)
    species_list, strain_list = find_same_rank()
    print("species的个数：" + str(len(species_list)))
    lineage_names = []
    for species_item in species_list:
        query_lineage_string = 'MATCH (n:microorganism)-[:CONNECTS*1..2]-(m) WHERE n.name = "' + species_item + '" and m.defineName = "lineage" RETURN m'
        if driver:
            lineage_nodes = run_query(driver, query_lineage_string)
            for lineage_item in lineage_nodes:
                lineage_name = lineage_item['m'].get("name")
                lineage_names.append(lineage_name)
    for strain_item in strain_list:
        query_lineage_string = 'MATCH (n:microorganism)-[:CONNECTS*1]-(m) WHERE n.name = "' + strain_item + '" and m.defineName = "lineage" RETURN m'
        if driver:
            lineage_nodes = run_query(driver, query_lineage_string)
            for lineage_item in lineage_nodes:
                lineage_name = lineage_item['m'].get("name")
                lineage_names.append(lineage_name)
    print("发育树中相关的种数量：" + str(len(lineage_names)))
    lineage_df = pd.read_csv("../kg/lineage_names.csv")
    lineage_all_names = lineage_df['node'].tolist()
    print("发育树中总数量：" + str(len(lineage_all_names)))
    delete_name = [elem for elem in lineage_all_names if elem not in lineage_names]
    print("发育树中需要删除的数量：" + str(len(delete_name)))
    print(delete_name)
    # 连接数据库并运行查询
    with driver.session() as session:
        for name in delete_name:
            query = f"MATCH (n {{name: '{name}'}})-[CONNECTS]-() DELETE n, CONNECTS"
            session.run(query)
    driver.close()


def genus_children(genus_list):
    microorganism_urls = name_to_url(genus_list)
    microorganism_json_data = pick_up_microorganism_information(microorganism_urls)


def extract_strain_sci_names(data):
    strain_sci_names = []
    if isinstance(data, list):
        for item in data:
            strain_sci_names.extend(extract_strain_sci_names(item))
    elif isinstance(data, dict):
        if "rank" in data and data["rank"] == "strain" and "sci_name" in data:
            strain_sci_names.append(data["sci_name"])
        if "children" in data:
            strain_sci_names.extend(extract_strain_sci_names(data["children"]))
    return strain_sci_names


if __name__ == "__main__":
    genus_list, species_list, strain_list = find_same_rank()
    print(genus_list)
