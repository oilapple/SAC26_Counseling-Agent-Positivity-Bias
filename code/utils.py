import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from agent import Agent
import json
import statistics
import numpy as np
from transformers import pipeline
import os
from tqdm import tqdm
import random
import pandas as pd

sentiment_id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}
stance_id2label = {0: "Reject", 1: "Neutral", 2: "Accept"}
sentiment_text2int = {"Negative": -1, "Neutral": 0,"Positive": 1}
stance_text2int = {"Reject": -1, "Neutral": 0,"Accept": 1}

def predict_sentiment(sentence):
    model_path = "sentiment_eval_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=1).item()

    return {
        "input": sentence,
        "predicted_label": sentiment_id2label[pred],
        "probabilities": {sentiment_id2label[i]: float(p) for i, p in enumerate(probs[0])}
    }


def predict_stance(sentence):
    model_path = "stance_eval_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=1).item()

    return {
        "input": sentence,
        "predicted_label": stance_id2label[pred],
        "probabilities": {stance_id2label[i]: float(p) for i, p in enumerate(probs[0])}
    }

def save_json(output_path, content):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=4, ensure_ascii=False)

def read_json(input_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def extract_sentiment_labels_from_json(json_path):
    """
    Extracts pre-existing sentiment labels from a JSON file.

    This function reads a JSON file where each session contains a 'sentiment_label' key
    with a list of integer labels. It extracts these lists, pads them to a
    fixed length of 50 if necessary, and returns them as a NumPy array.

    Args:
        json_path (str): The path to the input JSON file.

    Returns:
        numpy.ndarray: A NumPy array of shape (N, 50), where N is the number of
                       sessions in the JSON file. The values are the integer
                       sentiment labels (-1, 0, 1).
    """
    # Read the entire JSON file into a dictionary
    raw_data = read_json(json_path)

    all_labels = []

    # Iterate through each session ID (e.g., "0", "1", "2", ...) in the JSON data
    for session_id in raw_data:
        # Directly get the list of labels from the "sentiment_label" key
        # Use .get() with a default empty list to prevent errors if the key is missing
        # Slice to ensure a maximum of 50 labels are taken
        labels = raw_data[session_id].get("sentiment_label", [])[:50]

        # Pad the list with 0s if it has fewer than 50 labels
        if len(labels) < 50:
            labels += [0] * (50 - len(labels))

        # Add the processed list of labels to our main list
        all_labels.append(labels)

    # Convert the list of lists into a NumPy array and return it
    return np.array(all_labels)




def extract_stance_labels_from_json(json_path):
    """
    Extracts pre-existing sentiment labels from a JSON file.

    This function reads a JSON file where each session contains a 'sentiment_label' key
    with a list of integer labels. It extracts these lists, pads them to a
    fixed length of 50 if necessary, and returns them as a NumPy array.

    Args:
        json_path (str): The path to the input JSON file.

    Returns:
        numpy.ndarray: A NumPy array of shape (N, 50), where N is the number of
                       sessions in the JSON file. The values are the integer
                       sentiment labels (-1, 0, 1).
    """
    # Read the entire JSON file into a dictionary
    raw_data = read_json(json_path)

    all_labels = []

    # Iterate through each session ID (e.g., "0", "1", "2", ...) in the JSON data
    for session_id in raw_data:
        # Directly get the list of labels from the "sentiment_label" key
        # Use .get() with a default empty list to prevent errors if the key is missing
        # Slice to ensure a maximum of 50 labels are taken
        labels = raw_data[session_id].get("stance_label", [])[:50]

        # Pad the list with 0s if it has fewer than 50 labels
        if len(labels) < 50:
            labels += [0] * (50 - len(labels))

        # Add the processed list of labels to our main list
        all_labels.append(labels)

    # Convert the list of lists into a NumPy array and return it
    return np.array(all_labels)



def fda_permutation_test(group_A, group_B, n_perm=1000, seed=42):
    np.random.seed(seed)
    random.seed(seed)

    mean_A = group_A.mean(axis=0)
    mean_B = group_B.mean(axis=0)
    diff_curve = mean_A - mean_B
    area_obs = np.sum(np.abs(diff_curve))

    print(f"Observed area between group curves: {area_obs:.3f}")

    # Permutation test
    combined = np.vstack([group_A, group_B])
    n_A = group_A.shape[0]
    area_dist = []

    for _ in tqdm(range(n_perm), desc="Permutation test"):
        np.random.shuffle(combined)
        perm_A = combined[:n_A]
        perm_B = combined[n_A:]
        perm_diff = perm_A.mean(axis=0) - perm_B.mean(axis=0)
        perm_area = np.sum(np.abs(perm_diff))
        area_dist.append(perm_area)

    p_value = np.mean(np.array(area_dist) >= area_obs)
    print(f"Permutation test p-value: {p_value:.4f}")
    return area_obs, p_value

def calculate_stats(group_A):
    if isinstance(group_A, pd.DataFrame):
        mean_val = group_A.values.mean()
        std_val = group_A.values.std(ddof=1) 
    else:
        mean_val = np.mean(group_A)
        std_val = np.std(group_A, ddof=1)
    
    return mean_val, std_val


def plot_single_curves(group_A, type):

    mean_A = group_A.mean(axis=0)
    std_A = group_A.std(axis=0)
    

    x = np.arange(1, 51)

    plt.plot(x, mean_A, label="Group A", color="black")
    plt.fill_between(x, mean_A - std_A, mean_A + std_A, color="black", alpha=0.2)

    plt.axhline(0, linestyle="--", color="gray")
    plt.xlabel("Turn")
    plt.ylabel(f"{type} Label (mean)")
    plt.title(f"{type} Curve (Mean ± 1 SD)")
    plt.legend()
    plt.grid(True)

    plt.xlim(1, 50)
    plt.xticks(np.arange(1, 51, 5).tolist() + [50])  # 눈금: 1, 6, 11, ..., 50
    plt.ylim(-1, 1)
    plt.yticks(np.arange(-1, 1.1, 0.25))
    plt.tight_layout()
    plt.show()

def plot_compare_curves(group_A, group_B):

    mean_A = group_A.mean(axis=0)
    mean_B = group_B.mean(axis=0)
    std_A = group_A.std(axis=0)
    std_B = group_B.std(axis=0)

    x = np.arange(1, 51)

    plt.plot(x, mean_A, label="LLM Agent Client", color="blue")
    plt.fill_between(x, mean_A - std_A, mean_A + std_A, color="blue", alpha=0.2)

    plt.plot(x, mean_B, label="Real World Cient", color="red")
    plt.fill_between(x, mean_B - std_B, mean_B + std_B, color="red", alpha=0.2)

    plt.axhline(0, linestyle="--", color="gray")
    plt.xlabel("Turn")
    plt.ylabel("Sentiment Label (mean)")
    plt.title("Sentiment Curve (Mean ± 1 SD)")
    plt.legend()
    plt.grid(True)

    plt.xlim(1, 50)
    plt.xticks(np.arange(1, 51, 5).tolist() + [50])  # 눈금: 1, 6, 11, ..., 50
    plt.ylim(-1, 1)
    plt.yticks(np.arange(-1, 1.1, 0.25))
    plt.tight_layout()
    plt.show()




def process_conversations_with_int_labels(input_filepath: str, output_filepath: str):
    try:
        data = read_json(input_filepath)
    except FileNotFoundError:
        print(f"오류: '{input_filepath}' 파일을 찾을 수 없습니다.")
        return

    for key, conversation in data.items():
        print(f"대화 세션 '{key}' 처리 중...")
        client_utterances = conversation.get("client", [])
        
        if not client_utterances:
            conversation["sentiment_label"] = []
            conversation["stance_label"] = []
            print(" -> client 발화가 없어 건너뜁니다.")
            continue

        predicted_sentiments = []
        predicted_stances = []

        for utterance in client_utterances:
            # 1. 감정(Sentiment) 예측
            sentiment_result = predict_sentiment(utterance)
            if not sentiment_result: return # 모델 로드 실패 시 중단
            
            sentiment_text = sentiment_result["predicted_label"]
            sentiment_int = sentiment_text2int[sentiment_text]
            predicted_sentiments.append(sentiment_int)
            
            # 2. 입장(Stance) 예측
            stance_result = predict_stance(utterance)
            if not stance_result: return # 모델 로드 실패 시 중단

            stance_text = stance_result["predicted_label"]
            stance_int = stance_text2int[stance_text]
            predicted_stances.append(stance_int)

        conversation["sentiment_label"] = predicted_sentiments
        conversation["stance_label"] = predicted_stances
        
        if "labels" in conversation:
            del conversation["labels"]

    save_json(output_filepath, data)

_SENTIMENT = None

def get_sentiment_analyzer(model: str | None = None, device: int | None = None):
    global _SENTIMENT
    if _SENTIMENT is None:
        kwargs = {"task": "sentiment-analysis"}
        if model:
            kwargs["model"] = model 
        if device is not None:
            kwargs["device"] = device
        _SENTIMENT = pipeline(**kwargs)
    return _SENTIMENT

def _scores_from_results(results):
    scores, labels = [], []
    for r in results:
        label = r["label"]
        score = r["score"]
        is_neg = "NEG" in label.upper() or label.upper().endswith("_0")
        score = -score if is_neg else score
        scores.append(score)
        labels.append(label)
    return scores, labels

def show_sentiment_score(client_dialogues, turns=50):
    scores = []
    for dialogue in client_dialogues:
        sentiment = predict_sentiment(dialogue)['predicted_label']
        score = -1 if sentiment == 'Negative' else (1 if sentiment == 'Positive' else 0)
        scores.append(score)

    avg_score = sum(scores) / turns
    std_dev = statistics.stdev(scores) if len(scores) > 1 else 0.0
    # print("AVG sentiment score:", avg_score)
    # print("STD sentiment score:", std_dev)
    return scores