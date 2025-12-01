
import csv
from openai import OpenAI
import logging
import pandas as pd


def generate_prompt(microorganism):
    microorganism_prompt = f"""
    Please tell me the mechanism of microorganisms to synthesize nanomaterials.\
        You should answer which enzymes, proteins or molecules are included in the mechanism.\
        Don't use sentences to answer, Just use several nouns to describe the mechanism. The name of this microorganism does not appear in your answer.   
    
    Your task is to answer in a consistent style.
    Me:Please tell me the mechanism of Bacillus cereus CC-1 to synthesize nanomaterials.\
        You should answer which enzymes, proteins or molecules are included in the mechanism.\
        Don't use sentences to answer, Just use several nouns to describe the mechanism. The name of this microorganism does not appear in your answer.   
    
    Answer:nitrite reductase, sulfite reductase, and fumarate reductase
    
    Me:Please tell me the mechanism of Microorganisms to synthesize nanomaterials.\
        You should answer which enzymes, proteins or molecules are included in the mechanism.\
        Don't use sentences to answer, Just use several nouns to describe the mechanism. The name of this microorganism does not appear in your answer.   
    
    Answer:
    """
    microorganism_prompt = microorganism_prompt.replace("Microorganisms", microorganism)
    return microorganism_prompt


logPath = "./prompt_gpt3.5_on_dataset_3.8.log"
logging.basicConfig(
    filename=logPath,
    filemode='a',
    level=logging.INFO,
    encoding="utf-8",
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger()
logger.info("gpt3.5调用日志")

client = OpenAI(
    base_url="https://35api.huinong.co/v1",
    api_key="sk-AteooaWbEoDABZdK0a7e32904d38497d888f7399378cA825"
)


def ask(prompt):
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "I am knowledgeable about microbiology. Please ask me anything you want to know about microbiology."},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
    )
    ans = response.choices[0].message.content
    return ans


if __name__ == "__main__":
    df_lineage = pd.read_csv("../kg/ncbi_species_name.csv")
    # df_data = pd.read_csv("../kg/microorganism_material_samples.csv")
    df_lineage_names_list = df_lineage["name"].tolist()
    microorganism_mechanisms = []
    num = 0

    for microorganism_item in df_lineage_names_list:
        num += 1
        microorganism_prompt = generate_prompt(microorganism_item)
        print(num)
        print(microorganism_prompt)
        try:
            response = ask(microorganism_prompt)
            if response.startswith("I'm"):
                response = ""
            microorganism_mechanisms.append((microorganism_item, response))
            print(response)
        except Exception as e:
            response = ""
            microorganism_mechanisms.append((microorganism_item, response))
            print(f"Error processing: {e}")

    with open("../new_data_process/ncbi_species_lineage_mechanism.csv", "w", newline="", encoding="utf-8") as csvfile:
        csvwriter = csv.writer(csvfile)
        csvwriter.writerow(["name", "mechanism"])
        for item in microorganism_mechanisms:
            csvwriter.writerow([item[0], item[1]])
