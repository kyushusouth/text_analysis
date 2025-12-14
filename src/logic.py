from collections import defaultdict

import MeCab
import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer


class Tagger:
    def __init__(self, dic_dir: str) -> None:
        self.tagger = MeCab.Tagger(f"-d {dic_dir}")

    def tokenize(self, text: str) -> list[str]:
        node = self.tagger.parseToNode(text)
        words = []
        while node:
            if node.feature.split(",")[0] == "名詞":
                words.append(node.surface)
            node = node.next
        return words


def recommend_by_popular_words(
    df: pd.DataFrame, history_ids: list[int]
) -> list[tuple[int, int]]:
    history_texts = df[df["item_id"].isin(history_ids)]["processed_text"].tolist()
    word_count = defaultdict(int)

    for text in history_texts:
        for word in text.split():
            word_count[word] += 1

    scores = []
    candidates = df[~df["item_id"].isin(history_ids)]
    for row in candidates.itertuples():
        score = 0
        for word in row.processed_text.split():
            score += word_count[word]
        scores.append((row.item_id, score))

    return sorted(scores, key=lambda x: x[1], reverse=True)


def recommend_by_tfidf(
    df: pd.DataFrame, history_ids: list[int], ngram_range: tuple[int, int]
) -> list[tuple[int, float]]:
    vectorizer = TfidfVectorizer(ngram_range=ngram_range)
    tfidf_mat = vectorizer.fit_transform(df["processed_text"])

    target_indices = df[df["item_id"].isin(history_ids)].index
    user_vector = np.asarray(tfidf_mat[target_indices].mean(axis=0))

    similarities = cosine_similarity(user_vector, tfidf_mat)
    sim_scores = similarities.flatten()

    scores = []
    candidates = df[~df["item_id"].isin(history_ids)]
    for row in candidates.itertuples():
        score = sim_scores[row.Index].item()
        scores.append((row.item_id, score))

    return sorted(scores, key=lambda x: x[1], reverse=True)


def recommend_by_word2vec(
    df: pd.DataFrame, history_ids: list[int]
) -> list[tuple[int, float]]:
    sentences = [text.split() for text in df["processed_text"]]
    model = Word2Vec(
        sentences,
        vector_size=10,
        window=2,
        min_count=1,
        epochs=10,
        workers=1,
        seed=42,
    )

    def get_sentence_vector(text_list: list[str]) -> np.ndarray:
        vectors = [model.wv[word] for word in text_list if word in model.wv]
        if len(vectors) == 0:
            return np.zeros(model.vector_size)
        return np.mean(vectors, axis=0)

    item_vectors = np.array(
        [get_sentence_vector(text.split()) for text in df["processed_text"]]
    )

    target_indices = df[df["item_id"].isin(history_ids)].index
    user_vector = np.mean(item_vectors[target_indices], axis=0).reshape(1, -1)

    similarities = cosine_similarity(user_vector, item_vectors)
    sim_scores = similarities.flatten()

    scores = []
    candidates = df[~df["item_id"].isin(history_ids)]
    for row in candidates.itertuples():
        score = sim_scores[row.Index].item()
        scores.append((row.item_id, score))

    return sorted(scores, key=lambda x: x[1], reverse=True)


def recommend_by_bert(
    df: pd.DataFrame, history_ids: list[int]
) -> list[tuple[int, float]]:
    model_name = "tohoku-nlp/bert-base-japanese-v3"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    def get_sentence_vector(text: str) -> np.ndarray:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

    item_vectors = np.array([get_sentence_vector(text) for text in df["text"]])

    target_indices = df[df["item_id"].isin(history_ids)].index
    user_vector = np.mean(item_vectors[target_indices], axis=0).reshape(1, -1)

    similarities = cosine_similarity(user_vector, item_vectors)
    sim_scores = similarities.flatten()

    scores = []
    candidates = df[~df["item_id"].isin(history_ids)]
    for row in candidates.itertuples():
        score = sim_scores[row.Index].item()
        scores.append((row.item_id, score))

    return sorted(scores, key=lambda x: x[1], reverse=True)


def main() -> None:
    dic_dir = "/opt/homebrew/lib/mecab/dic/mecab-ipadic-neologd"
    tagger = Tagger(dic_dir)
    items_data = [
        {"item_id": 1, "text": "超高性能 ゲーミング ノートPC 最新GPU搭載"},
        {"item_id": 2, "text": "ビジネス用 軽量 ノートPC 持ち運び便利 Office付き"},
        {"item_id": 3, "text": "ゲーミング マウス 光る 有線 プロ仕様"},
        {"item_id": 4, "text": "ワイヤレス マウス 静音 設計 オフィス 最適"},
        {"item_id": 5, "text": "北海道産 新鮮 美味しい りんご 訳あり"},
        {"item_id": 6, "text": "甘い みかん 産地直送 ビタミンC 豊富"},
        {"item_id": 7, "text": "メンズ 本革 レザー ジャケット 春物"},
        {"item_id": 8, "text": "ナイロン ジャケット 防水 アウトドア ウェア"},
    ]
    df_items = pd.DataFrame(items_data)
    df_items["processed_text"] = df_items["text"].apply(
        lambda x: " ".join(tagger.tokenize(x))
    )
    history_ids = [1, 3]

    rec_1 = recommend_by_popular_words(df_items, history_ids)
    rec_2 = recommend_by_tfidf(df_items, history_ids, (1, 2))
    rec_3 = recommend_by_word2vec(df_items, history_ids)
    rec_4 = recommend_by_bert(df_items, history_ids)

    recs = [rec_1, rec_2, rec_3, rec_4]
    for rec in recs:
        print([item_score[0] for item_score in rec])


if __name__ == "__main__":
    main()
