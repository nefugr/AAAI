#!/usr/bin/env python
# -*- coding: utf-8 -*-
# build_all_databases.py

import copy
import json
import time
import nltk
import spacy
from tqdm import tqdm
import os
import argparse
from collections import defaultdict, Counter
import pickle
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import math
import torch # 导入torch以检查GPU
from sklearn.decomposition import PCA
import joblib
import random
from scipy.stats import entropy
from joblib import Parallel, delayed
import lightgbm as lgb
import xgboost as xgb
from typing import Optional, Union, List, Tuple
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import roc_curve, auc

import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

# --- 全局常量 ---
UNK_TOKEN = "<UNK>"
LABEL_HUMAN = 1
LABEL_AI = 0
SBERT_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # 可在配置中修改
SBERT_ENCODE_BATCH_SIZE = 256

# CBOW 常量
CBOW_PADDING_START_TOKEN = "<s>"
CBOW_PADDING_END_TOKEN = "</s>"
CBOW_DB_PREFIX_HUMAN = "human_cbow"
CBOW_DB_PREFIX_AI = "ai_cbow"
CBOW_DB_FILENAME_TEMPLATE = "{PREFIX}_L{L}R{R}.pkl"

# Skip-gram 常量
SKIPGRAM_PADDING_TOKEN = "<p>"
SKIPGRAM_DB_PREFIX_HUMAN = "human_skipgram"
SKIPGRAM_DB_PREFIX_AI = "ai_skipgram"
SKIPGRAM_DB_FILENAME_TEMPLATE = "{PREFIX}_W{W}.pkl"

# kNN-LM 常量
KNNLM_DATSTORE_SUBDIR_TEMPLATE = "knnlm_datastore_CL{CL}_TL{TL}"
KNNLM_DB_PREFIX_HUMAN = "human_knnlm"
KNNLM_DB_PREFIX_AI = "ai_knnlm"
KNNLM_FAISS_INDEX_FILENAME_TEMPLATE = "{PREFIX}_faiss_index_CL{CL}_TL{TL}_dim{DIM}.ivfpq"
KNNLM_PCA_MODEL_FILENAME_TEMPLATE = "{PREFIX}_pca_model_CL{CL}_TL{TL}_dim{DIM}.pkl"
KNNLM_TARGET_WORDS_FILENAME_TEMPLATE = "{PREFIX}_tgt_embeds_CL{CL}_TL{TL}.npy"

# Word N-gram 常量
WORD_NGRAM_DB_FILENAME_TEMPLATE = "ngram_db_n{N}_mf{MF}_gentle.json"
POS_NGRAM_DB_FILENAME_TEMPLATE = "pos_ngram_db_n{N}.json"

DEP_NGRAM_DB_FILENAME_TEMPLATE = "dep_ngram_db_n{N}.json"

# --- 辅助函数 ---

import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, precision_score, recall_score, \
    accuracy_score, f1_score


# def get_roc_metrics(real_preds, sample_preds):
#     real_labels = [0] * len(real_preds) + [1] * len(sample_preds)
#     predicted_probs = real_preds + sample_preds

#     fpr, tpr, thresholds = roc_curve(real_labels, predicted_probs)
#     roc_auc = auc(fpr, tpr)

#     # Youden's J statistic
#     optimal_idx = np.argmax(tpr - fpr)
#     optimal_threshold = thresholds[optimal_idx]

#     predictions = [1 if prob >= optimal_threshold else 0 for prob in predicted_probs]
#     conf_matrix = confusion_matrix(real_labels, predictions)
#     precision = precision_score(real_labels, predictions)
#     recall = recall_score(real_labels, predictions)
#     f1 = f1_score(real_labels, predictions)
#     accuracy = accuracy_score(real_labels, predictions)
#     tpr_at_fpr_0_01 = np.interp(0.01 / 100, fpr, tpr)

#     return float(roc_auc), float(optimal_threshold), conf_matrix.tolist(), float(
#         precision), float(recall), float(f1), float(accuracy), float(tpr_at_fpr_0_01)


def get_roc_metrics(real_preds, sample_preds):
    real_labels = [LABEL_HUMAN] * len(real_preds) + [LABEL_AI] * len(sample_preds)
    predicted_probs = real_preds + sample_preds

    fpr, tpr, thresholds = roc_curve(real_labels, predicted_probs,pos_label=LABEL_AI)
    roc_auc = auc(fpr, tpr)

    # Youden's J statistic
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]

    predictions = [LABEL_AI if prob >= optimal_threshold else LABEL_HUMAN for prob in predicted_probs]
    conf_matrix = confusion_matrix(real_labels, predictions)
    precision = precision_score(real_labels, predictions,pos_label=LABEL_AI)
    recall = recall_score(real_labels, predictions,pos_label=LABEL_AI)
    f1 = f1_score(real_labels, predictions,pos_label=LABEL_AI)
    accuracy = accuracy_score(real_labels, predictions)
    tpr_at_fpr_0_01 = np.interp(0.05, fpr, tpr)

    return float(roc_auc), float(optimal_threshold), conf_matrix.tolist(), float(
        precision), float(recall), float(f1), float(accuracy), float(tpr_at_fpr_0_01)





def print_title(title):
    """打印一个带边框的标题，用于美化输出。"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)

# NLP_PROCESSOR = None

# def ensure_spacy_model():
#     """确保spaCy模型已加载到全局变量中"""
#     global NLP_PROCESSOR
#     if NLP_PROCESSOR is None:
#         try:
#             try:
#                 spacy.require_gpu()
#                 print("启用spaCy GPU")
#                 model_name = os.environ.get("SPACY_MODEL", "en_core_web_sm")
#             except Exception:
#                 model_name = os.environ.get("SPACY_MODEL", "en_core_web_sm")
#             print(f"加载spaCy模型 '{model_name}'...")
#             NLP_PROCESSOR = spacy.load(model_name)
#             print("spaCy模型加载完成。")
#         except OSError:
#             print("错误: spaCy模型未找到 python -m spacy download en_core_web_trf 或 en_core_web_sm")
#             exit()

# def ensure_nltk_resources():
#     """确保NLTK的核心分词器模型已下载"""
#     try:
#         nltk.data.find('tokenizers/punkt')
#         nltk.data.find('taggers/averaged_perceptron_tagger_eng')
#     except nltk.downloader.DownloadError:
#         print("Downloading NLTK resource: punkt...")
#         nltk.download('punkt', quiet=True)
#         print("Downloading NLTK resource: averaged_perceptron_tagger...")
#         nltk.download('averaged_perceptron_tagger', quiet=True)
#         print("Download complete.")
SBERT_TOKENIZER = None


# def get_pos_tags(text: str) -> list[str]:
#     """对文本进行分词和词性标注，返回词性标签序列。"""
#     ensure_spacy_model()
#     if not isinstance(text, str) or not text.strip():
#         return []
#     doc = NLP_PROCESSOR(text)
#     return [t.pos_ for t in doc]

# def get_dependency_relations(text: str) -> list[str]:
#     """获取文本的依存关系"""
#     ensure_spacy_model()
#     doc = NLP_PROCESSOR(text)
#     return [token.dep_ for token in doc]

# def get_pos_tags_batch(texts: list[str], batch_size: int = 256) -> list[list[str]]:
#     ensure_spacy_model()
#     docs = NLP_PROCESSOR.pipe(texts, batch_size=batch_size)
#     return [[t.tag_ for t in doc] for doc in docs]

# def get_dependency_relations_batch(texts: list[str], batch_size: int = 256) -> list[list[str]]:
#     ensure_spacy_model()
#     docs = NLP_PROCESSOR.pipe(texts, batch_size=batch_size)
#     return [[t.dep_ for t in doc] for doc in docs]

def get_tokens_final(text: str, tokenizer=None, lower=True,use_word_level=False) -> list[str]:
    """一个健壮的、用于所有模型统一的分词器"""
    if not isinstance(text, str) or not text.strip():
        return []

    if not use_word_level:
        # 使用模型的分词器 (subword)
        return tokenizer.tokenize(text)
    else:
        if lower:
            text = text.lower()
        # 使用词级分词 (nltk)
        initial_tokens = nltk.word_tokenize(text)
        processed_tokens = []
        for token in initial_tokens:
            if not any(c.isalnum() for c in token):
                continue
            if token.isdigit():
                processed_tokens.append("<NUM>")
                continue
            if len(token) > 25:
                continue
            processed_tokens.append(token)
        return processed_tokens


class POSNGramDatabaseBuilder:
    def __init__(self, n: int, smooth: float, shared_vocab: set, nlp_processor):
        self.n = n
        self.smooth = smooth
        self.vocab = shared_vocab
        self.nlp = nlp_processor
        self.human_ngrams = defaultdict(lambda: defaultdict(float))
        self.ai_ngrams = defaultdict(lambda: defaultdict(float))

    def _build_single_db_counts(self, texts: list, raw_counts_db: defaultdict, desc_prefix: str):
        print(f"      批量处理 {len(texts)} 条文本 POS 标注...")
        t0 = time.time()
        docs = self.nlp.pipe(texts, batch_size=256)
        all_pos_tags = [[t.tag_ for t in doc] for doc in docs]
        t1 = time.time()
        print(f"POS编码耗时{t1-t0:.2f}s")
        for pos_tags in tqdm(all_pos_tags, desc=f"      {desc_prefix} POS N-gram计数", leave=True, mininterval=1.0):
            if not pos_tags:
                continue
            for current_n_order in range(1, self.n + 1):
                for i in range(len(pos_tags) - current_n_order + 1):
                    context_tuple = tuple(pos_tags[i : i + current_n_order - 1])
                    target_pos = pos_tags[i + current_n_order - 1]
                    raw_counts_db[context_tuple][target_pos] += 1
    def _convert_counts_to_probs(self, raw_counts_db: defaultdict, prob_db: defaultdict, db_desc: str):
        global_vocab_size = len(self.vocab)
        for context_tuple, targets in tqdm(raw_counts_db.items(), desc=f"      {db_desc} 概率转换"):
            sum_counts = sum(targets.values())
            denominator = sum_counts + self.smooth * global_vocab_size
            if denominator == 0: continue
            for target_pos, count in targets.items():
                prob_db[context_tuple][target_pos] = (count + self.smooth) / denominator

    def build_databases(self, human_texts: list, ai_texts: list):
        human_raw_counts = defaultdict(Counter)
        ai_raw_counts = defaultdict(Counter)
        print(f"    构建人类POS N-gram数据库 (N={self.n}");
        self._build_single_db_counts(human_texts, human_raw_counts, "人类")
        self._convert_counts_to_probs(human_raw_counts, self.human_ngrams, "人类")
        print(f"    构建AI POS N-gram数据库 (N={self.n}");
        self._build_single_db_counts(ai_texts, ai_raw_counts, "AI")
        self._convert_counts_to_probs(ai_raw_counts, self.ai_ngrams, "AI")

    def _serialize(self, db: defaultdict) -> dict:
        """将POS N-gram数据库序列化为适合JSON的格式"""
        serialized = {}
        for context, targets in db.items():
            context_key = json.dumps(list(context))
            serialized[context_key] = dict(targets)
        return serialized

    def save_databases(self, path: str):
        print(f"  保存POS N-gram数据库到: {path}...")
        data = {
            'human': self._serialize(self.human_ngrams),
            'ai': self._serialize(self.ai_ngrams),
            'n_model': self.n,
            'vocab': list(self.vocab),
            'smooth': self.smooth
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        print(f"    pos n-gram数据库成功保存。")
# --- N-gram 数据库类 ---
class NGramDatabaseWithBackoff:
    def __init__(self, n: int, smooth: float, shared_vocab: set, tokenizer):
        self.n = n
        self.smooth = smooth
        self.vocab = shared_vocab
        self.tokenizer = tokenizer
        self.human_ngrams = defaultdict(lambda: defaultdict(float))
        self.ai_ngrams = defaultdict(lambda: defaultdict(float))

    def _map_tokens_to_vocab(self, tokens: list) -> list:
        return [token if token in self.vocab else UNK_TOKEN for token in tokens]

    def _build_single_db_counts(self, texts: list, raw_counts_db: defaultdict, desc_prefix: str):
        for text in tqdm(texts, desc=f"      {desc_prefix} N-gram计数", leave=True, mininterval=1.0):
            use_word_level = (self.tokenizer is None)
            # 使用统一的分词器
            mapped_tokens = self._map_tokens_to_vocab(get_tokens_final(text,self.tokenizer,use_word_level=use_word_level))
            if not mapped_tokens: continue

            for current_n_order in range(1, self.n + 1):
                for i in range(len(mapped_tokens) - current_n_order + 1):
                    context_tuple = tuple(mapped_tokens[i : i + current_n_order - 1])
                    target_word = mapped_tokens[i + current_n_order - 1]
                    raw_counts_db[context_tuple][target_word] += 1

    def _convert_counts_to_probs(self, raw_counts_db: defaultdict, prob_db: defaultdict, db_desc: str):
        global_vocab_size = len(self.vocab)
        for context_tuple, targets in tqdm(raw_counts_db.items(), desc=f"      {db_desc} 概率转换"):
            sum_counts = sum(targets.values())
            denominator = sum_counts + self.smooth * global_vocab_size
            if denominator == 0: continue
            for target_word, count in targets.items():
                prob_db[context_tuple][target_word] = (count + self.smooth) / denominator

    def build_databases(self, human_texts: list, ai_texts: list):
        human_raw_counts = defaultdict(Counter)
        ai_raw_counts = defaultdict(Counter)
        print(f"    构建人类词N-gram数据库 (N={self.n}, 支持回退)...");
        self._build_single_db_counts(human_texts, human_raw_counts, "人类")
        self._convert_counts_to_probs(human_raw_counts, self.human_ngrams, "人类")
        print(f"    构建AI词N-gram数据库 (N={self.n}, 支持回退)...");
        self._build_single_db_counts(ai_texts, ai_raw_counts, "AI")
        self._convert_counts_to_probs(ai_raw_counts, self.ai_ngrams, "AI")

    def _serialize(self, db: defaultdict) -> dict:
        """将N-gram数据库序列化为适合JSON的格式"""
        serialized = {}
        for context, targets in db.items():
            context_key = json.dumps(list(context))
            serialized[context_key] = dict(targets)
        return serialized

    def save_databases(self, path: str):
        print(f"  保存词N-gram数据库到: {path}...")
        data = {
            'human': self._serialize(self.human_ngrams),
            'ai': self._serialize(self.ai_ngrams),
            'n_model': self.n,
            'vocab': list(self.vocab),
            'smooth': self.smooth,
            'unk_token': UNK_TOKEN
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        print(f"    数据库成功保存。")

class DependencyNgramDatabaseBuilder:
    """一个专门用于构建依存关系N-gram数据库的类"""
    def __init__(self, n: int, smooth: float, shared_vocab: set, nlp_processor):
        self.n = n
        self.smooth = smooth
        self.vocab = shared_vocab # 依存关系标签的词汇表
        self.nlp = nlp_processor
        self.human_ngrams = defaultdict(lambda: defaultdict(float))
        self.ai_ngrams = defaultdict(lambda: defaultdict(float))

    def _build_single_db_counts(self, texts: list, raw_counts_db: defaultdict, desc_prefix: str):
        """核心逻辑：批量依存解析"""
        print(f"      批量处理 {len(texts)} 条文本依存解析..")
        t0 = time.time()
        docs = self.nlp.pipe(texts, batch_size=256)
        all_dep_tags = [[t.dep_ for t in doc] for doc in docs]
        t1 = time.time()
        print(f"依存关系编码耗时{t1-t0:.2f}s")
        for dep_tags in tqdm(all_dep_tags, desc=f"      {desc_prefix} Dep N-gram计数", leave=True, mininterval=1.0):
            if not dep_tags:
                continue
            for current_n_order in range(1 , self.n + 1):
                for i in range(len(dep_tags) - current_n_order + 1):
                    context_tuple = tuple(dep_tags[i : i + current_n_order - 1])
                    target_tag = dep_tags[i + current_n_order - 1]
                    raw_counts_db[context_tuple][target_tag] += 1

    def _convert_counts_to_probs(self, raw_counts_db: defaultdict, prob_db: defaultdict, db_desc: str):
        """此函数可直接复用"""
        global_vocab_size = len(self.vocab)
        for context_tuple, targets in tqdm(raw_counts_db.items(), desc=f"      {db_desc} 概率转换"):
            sum_counts = sum(targets.values())
            denominator = sum_counts + self.smooth * global_vocab_size
            if denominator == 0: continue
            for target_tag, count in targets.items():
                prob_db[context_tuple][target_tag] = (count + self.smooth) / denominator

    def build_databases(self, human_texts: list, ai_texts: list):
        human_raw_counts = defaultdict(Counter)
        ai_raw_counts = defaultdict(Counter)
        print(f"    构建人类Dependency N-gram数据库 (N={self.n})...");
        self._build_single_db_counts(human_texts, human_raw_counts, "人类")
        self._convert_counts_to_probs(human_raw_counts, self.human_ngrams, "人类")
        print(f"    构建AI Dependency N-gram数据库 (N={self.n})...");
        self._build_single_db_counts(ai_texts, ai_raw_counts, "AI")
        self._convert_counts_to_probs(ai_raw_counts, self.ai_ngrams, "AI")

    def _serialize(self, db: defaultdict) -> dict:
        """此函数可直接复用"""
        serialized = {}
        for context, targets in db.items():
            context_key = json.dumps(list(context))
            serialized[context_key] = dict(targets)
        return serialized

    def save_databases(self, path: str):
        print(f"  保存Dependency N-gram数据库到: {path}...")
        data = {
            'human': self._serialize(self.human_ngrams),
            'ai': self._serialize(self.ai_ngrams),
            'n_model': self.n,
            'vocab': list(self.vocab),
            'smooth': self.smooth
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        print(f"    Dependency N-gram数据库成功保存。")

class KNNLMSemanticBuilder:
    def __init__(self, sbert_model: SentenceTransformer,context_len: int, tgt_len: int,
                 pca_dim: int, ivfpq_m: int, device: str = 'cuda',batch_size: int = 128):
        self.pca_dim = pca_dim
        self.ivfpq_m = ivfpq_m
        self.device = device

        self.sbert_model = sbert_model
        self.tokenizer = self.sbert_model.tokenizer

        print("    SBERT模型加载完成。")

        self.human_tgt_embed_dists = []
        self.ai_tgt_embed_dists = []
        self.pca_model = None
        self.index_human = None
        self.index_ai = None
        self.context_len = context_len
        self.tgt_len = tgt_len
        self.batch_size = batch_size
        self.human_avg_tgt_embeds = None
        self.ai_avg_tgt_embeds = None

    def build_databases(self, human_texts: list, ai_texts: list):
        """
        流程:
        1. 从人类和 AI 文本中提取所有唯一的上下文-目标对。
        2. 一次性批量编码所有唯一的上下文和目标词，以最大限度地减少冗余计算。
        3. 为每个唯一的上下文，计算其对应目标词的加权平均嵌入向量。
        4. 训练一个 PCA 模型来降低上下文嵌入的维度。
        5. 使用降维后的上下文嵌入构建 Faiss 索引。
        """

        # --- 步骤 1: 提取上下文和目标 ---
        print(f"    构建kNN-LM数据库 (CL={self.context_len}, TL={self.tgt_len})...")
        human_grouped_targets = defaultdict(list)
        for text in tqdm(human_texts, desc="    提取人类上下文-目标对", leave=False):
            pairs = segment_text_to_knn_lm_pairs(text, self.context_len, self.tgt_len)
            for ctx_str, tgt_str in pairs:
                human_grouped_targets[ctx_str].append(tgt_str)

        ai_grouped_targets = defaultdict(list)
        for text in tqdm(ai_texts, desc="      提取AI上下文-目标对   ", leave=False):
            pairs = segment_text_to_knn_lm_pairs(text, self.context_len, self.tgt_len)
            for ctx_str, tgt_str in pairs:
                ai_grouped_targets[ctx_str].append(tgt_str)

        human_unique_ctx_list = list(human_grouped_targets.keys())
        ai_unique_ctx_list = list(ai_grouped_targets.keys())

        # --- 步骤 2: 一次性批量编码所有唯一项 ---
        # 编码所有唯一的上下文
        all_unique_contexts = list(set(human_unique_ctx_list + ai_unique_ctx_list))
        print(f"\n     批量编码 {len(all_unique_contexts)} 个唯一上下文...")
        context_embeds_map = {}
        if all_unique_contexts:
            embeds = self.sbert_model.encode(
                all_unique_contexts, batch_size=self.batch_size, show_progress_bar=True, convert_to_numpy=True
            ).astype('float32')
            context_embeds_map = {ctx: emb for ctx, emb in zip(all_unique_contexts, embeds)}

        # 编码所有唯一的目标词
        all_human_targets = set(tgt for tgts in human_grouped_targets.values() for tgt in tgts)
        all_ai_targets = set(tgt for tgts in ai_grouped_targets.values() for tgt in tgts)
        all_unique_targets = list(all_human_targets.union(all_ai_targets))
        print(f"     批量编码 {len(all_unique_targets)} 个唯一目标词...")
        target_embeds_map = {}
        if all_unique_targets:
            embeds = self.sbert_model.encode(
                all_unique_targets, batch_size=self.batch_size, show_progress_bar=True, convert_to_numpy=True
            ).astype('float32')
            target_embeds_map = {tgt: emb for tgt, emb in zip(all_unique_targets, embeds)}

        # --- 步骤 3: 计算平均目标嵌入 ---
        print("    计算加权平均目标嵌入...")
        # 为人类数据计算
        self.human_avg_tgt_embeds = np.zeros((len(human_unique_ctx_list), self.sbert_model.get_sentence_embedding_dimension()), dtype='float32')
        for i, ctx_str in enumerate(tqdm(human_unique_ctx_list, desc="      - 人类数据")):
            counts = Counter(human_grouped_targets[ctx_str])
            embeds_to_avg, weights = [], []
            for target, count in counts.items():
                if target in target_embeds_map:
                    embeds_to_avg.append(target_embeds_map[target])
                    weights.append(count)
            if embeds_to_avg:
                avg_embed = np.average(np.array(embeds_to_avg), axis=0, weights=np.array(weights))
                self.human_avg_tgt_embeds[i] = avg_embed / (np.linalg.norm(avg_embed) + 1e-12)

        # 为AI数据计算
        self.ai_avg_tgt_embeds = np.zeros((len(ai_unique_ctx_list), self.sbert_model.get_sentence_embedding_dimension()), dtype='float32')
        for i, ctx_str in enumerate(tqdm(ai_unique_ctx_list, desc="      - AI数据  ")):
            counts = Counter(ai_grouped_targets[ctx_str])
            embeds_to_avg, weights = [], []
            for target, count in counts.items():
                if target in target_embeds_map:
                    embeds_to_avg.append(target_embeds_map[target])
                    weights.append(count)
            if embeds_to_avg:
                avg_embed = np.average(np.array(embeds_to_avg), axis=0, weights=np.array(weights))
                self.ai_avg_tgt_embeds[i] = avg_embed / (np.linalg.norm(avg_embed) + 1e-12)

        # --- 步骤 4 & 5: PCA 和 Faiss 索引构建 ---
        print("   构建Faiss索引...")
        human_ctx_embeds = np.array([context_embeds_map[ctx] for ctx in human_unique_ctx_list], dtype='float32')
        ai_ctx_embeds = np.array([context_embeds_map[ctx] for ctx in ai_unique_ctx_list], dtype='float32')

        # all_embeds = []
        # if human_ctx_embeds.size > 0: all_embeds.append(human_ctx_embeds)
        # if ai_ctx_embeds.size > 0: all_embeds.append(ai_ctx_embeds)

        # if not all_embeds:
        #     print("      没有可用于构建索引的上下文嵌入，任务完成。")
        #     return

        # combined_embeds = np.vstack(all_embeds)
        # n_samples, n_features = combined_embeds.shape
        # pca_dim = min(self.pca_dim, n_samples, n_features)

        # print(f"      训练PCA模型，降维到 {pca_dim} 维...")
        # self.pca_model = PCA(n_components=pca_dim, random_state=42)
        # self.pca_model.fit(combined_embeds)

        # human_embeds_pca = self.pca_model.transform(human_ctx_embeds) if human_ctx_embeds.size > 0 else np.array([])
        # ai_embeds_pca = self.pca_model.transform(ai_ctx_embeds) if ai_ctx_embeds.size > 0 else np.array([])

        if human_ctx_embeds.size > 0: faiss.normalize_L2(human_ctx_embeds)
        if ai_ctx_embeds.size > 0: faiss.normalize_L2(ai_ctx_embeds)

        def _pick_m(dim: int, preferred: int) -> int:
            m = min(preferred, dim)
            while m > 1 and (dim % m) != 0: m -= 1
            return max(1, m)

        nbits = 8

        if human_ctx_embeds.size > 0:
            n_samples, dim = human_ctx_embeds.shape
            nlist = min(max(4, int(math.sqrt(n_samples) / 4)), 1024)
            quantizer = faiss.IndexFlatIP(dim)
            m = _pick_m(dim, self.ivfpq_m)
            self.index_human = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
            self.index_human.train(human_ctx_embeds)
            self.index_human.add(human_ctx_embeds)
            print(f"      人类Faiss索引构建完成 (nlist={nlist}, samples={n_samples}, m={m})")

        if ai_ctx_embeds.size > 0:
            n_samples, dim = ai_ctx_embeds.shape
            nlist = min(max(4, int(math.sqrt(n_samples) / 4)), 1024)
            quantizer = faiss.IndexFlatIP(dim)
            m = _pick_m(dim, self.ivfpq_m)
            self.index_ai = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
            self.index_ai.train(ai_ctx_embeds)
            self.index_ai.add(ai_ctx_embeds)
            print(f"      AI Faiss索引构建完成 (nlist={nlist}, samples={n_samples}, m={m})")


    def save_databases(self, output_dir: str):
        if (self.index_human is None and self.index_ai is None):
            print("  kNN-LM数据库为空，跳过保存。")
            return

        knnlm_subdir = os.path.join(output_dir, KNNLM_DATSTORE_SUBDIR_TEMPLATE.format(CL=self.context_len,TL=self.tgt_len))
        if not os.path.exists(knnlm_subdir):
            os.makedirs(knnlm_subdir)
        feature_dim = self.sbert_model.get_sentence_embedding_dimension()
        #pca_dim = self.pca_model.n_components_
        h_idx_fname = KNNLM_FAISS_INDEX_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_HUMAN, CL=self.context_len, TL=self.tgt_len, DIM=feature_dim)
        a_idx_fname = KNNLM_FAISS_INDEX_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_AI, CL=self.context_len, TL=self.tgt_len, DIM=feature_dim)

        # 注意：为 NumPy 数组使用 .npy 后缀
        h_tgt_fname_npy = KNNLM_TARGET_WORDS_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_HUMAN, CL=self.context_len, TL=self.tgt_len)
        a_tgt_fname_npy = KNNLM_TARGET_WORDS_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_AI, CL=self.context_len, TL=self.tgt_len)

        #pca_fname = KNNLM_PCA_MODEL_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_HUMAN, CL=self.context_len, TL=self.tgt_len, DIM=pca_dim) # PCA模型是共享的，用human前缀即可

        # 3. 拼接完整路径
        h_idx_path = os.path.join(knnlm_subdir, h_idx_fname)
        a_idx_path = os.path.join(knnlm_subdir, a_idx_fname)
        h_tgt_path_npy = os.path.join(knnlm_subdir, h_tgt_fname_npy)
        a_tgt_path_npy = os.path.join(knnlm_subdir, a_tgt_fname_npy)


        # 4. 保存 PCA 模型
        #joblib.dump(self.pca_model, pca_path)
        #print(f"    - PCA模型已保存到: {os.path.basename(pca_path)}")

        # 5. 保存人类数据库（如果存在）
        if self.index_human and hasattr(self, 'human_avg_tgt_embeds'):
            faiss.write_index(self.index_human, h_idx_path)
            np.save(h_tgt_path_npy, self.human_avg_tgt_embeds)
            print(f"    - 人类Faiss索引和平均目标嵌入已保存。")
        else:
            print("    - (跳过) 未找到可保存的人类 kNN-LM 数据。")

        # 6. 保存AI数据库（如果存在）
        if self.index_ai and hasattr(self, 'ai_avg_tgt_embeds'):
            faiss.write_index(self.index_ai, a_idx_path)
            np.save(a_tgt_path_npy, self.ai_avg_tgt_embeds)
            print(f"    - AI Faiss索引和平均目标嵌入已保存。")
        else:
            print("    - (跳过) 未找到可保存的AI kNN-LM 数据。")

        print(f"    kNN-LM数据库成功保存。")

def segment_text_to_knn_lm_pairs(text_doc: str, ctx_len: int, tgt_len: int):
    original_tokens = get_tokens_final(text_doc, tokenizer=None, use_word_level=True)  # 词级分词

    pairs = []

    if len(original_tokens) < ctx_len + tgt_len:
        return pairs
    step_size = tgt_len

    for i in range(0, len(original_tokens) - ctx_len - tgt_len + 1, step_size):
        ctx_words_for_sbert = original_tokens[i : i + ctx_len]
        target_words = original_tokens[i + ctx_len : i + ctx_len + tgt_len]  # 移除映射

        ctx_str_for_sbert = ' '.join(ctx_words_for_sbert)
        target_str_for_sbert = ' '.join(target_words)
        if ctx_str_for_sbert.strip() and target_str_for_sbert.strip():
            pairs.append((ctx_str_for_sbert, target_str_for_sbert))

    return pairs




# --- 特征检测器基类 ---
class FeatureDetector:
    def __init__(self):
        pass

    def load_databases(self, db_path):
        """从指定路径加载数据库"""
        raise NotImplementedError("子类必须实现此方法")

    def compute_features(self, text):
        """计算文本的特征值，返回(人类模型分数, AI模型分数)元组"""
        raise NotImplementedError("子类必须实现此方法")

class DependencyNgramDetector(FeatureDetector):
    """从依存关系序列中提取特征的检测器"""
    def __init__(self):
        super().__init__()
        self.n = None
        self.human_ngrams = None
        self.ai_ngrams = None
        self.vocab = None

    def load_databases(self, db_path, tokenizer=None):
        """加载Dependency N-gram数据库"""
        print(f"加载Dependency N-gram数据库: {db_path}")
        with open(db_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.n = data['n_model']
        self.vocab = set(data['vocab'])

        self.human_ngrams = defaultdict(lambda: defaultdict(float))
        for context_key, targets in data['human'].items():
            context_tuple = tuple(json.loads(context_key))
            self.human_ngrams[context_tuple].update(targets)

        self.ai_ngrams = defaultdict(lambda: defaultdict(float))
        for context_key, targets in data['ai'].items():
            context_tuple = tuple(json.loads(context_key))
            self.ai_ngrams[context_tuple].update(targets)

        print(f"Dependency N-gram数据库加载完成 (N={self.n})")

    def compute_features(self, dep_tags: list[str]):
        """计算Dependency N-gram特征值"""

        human_log_probs, ai_log_probs = [], []

        for i in range(self.n - 1, len(dep_tags)):
            target_tag = dep_tags[i]

            # --- 人类模型概率回退查找与深度记录 ---
            human_prob = 1e-10
            for ctx_len in range(min(self.n - 1, i), -1, -1):
                context = tuple(dep_tags[i - ctx_len:i])
                if context in self.human_ngrams and target_tag in self.human_ngrams[context]:
                    human_prob = self.human_ngrams[context][target_tag]
                    break

            # --- AI模型概率回退查找与深度记录 ---
            ai_prob = 1e-10
            for ctx_len in range(min(self.n - 1, i), -1, -1):
                context = tuple(dep_tags[i - ctx_len:i])
                if context in self.ai_ngrams and target_tag in self.ai_ngrams[context]:
                    ai_prob = self.ai_ngrams[context][target_tag]

                    break

            human_log_probs.append(math.log(human_prob))
            ai_log_probs.append(math.log(ai_prob))

        return human_log_probs, ai_log_probs



class POSNgramDetector(FeatureDetector):
    def __init__(self):
        super().__init__()
        self.n = None
        self.human_ngrams = None
        self.ai_ngrams = None
        self.vocab = None # POS标签的词汇表

    def load_databases(self, db_path, tokenizer=None): # tokenizer参数保留以保持接口一致，但此处不用
        """加载POS N-gram数据库"""
        print(f"加载POS N-gram数据库: {db_path}")
        with open(db_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.n = data['n_model']
        self.vocab = set(data['vocab'])

        self.human_ngrams = defaultdict(lambda: defaultdict(float))
        for context_key, targets in data['human'].items():
            context_tuple = tuple(json.loads(context_key))
            self.human_ngrams[context_tuple].update(targets)

        self.ai_ngrams = defaultdict(lambda: defaultdict(float))
        for context_key, targets in data['ai'].items():
            context_tuple = tuple(json.loads(context_key))
            self.ai_ngrams[context_tuple].update(targets)

        print(f"POS N-gram数据库加载完成 (N={self.n})")

    def compute_features(self, pos_tags: list[str]):
        """计算POS N-gram特征值"""


        human_log_probs = []
        ai_log_probs = []

        for i in range(self.n - 1, len(pos_tags)):
            target_tag = pos_tags[i]
            # POS标签词汇表通常很小，我们不需要UNK映射

            max_context_len = min(self.n - 1, i)
            human_prob, ai_prob = 1e-10, 1e-10 # 默认平滑值

            # --- 人类模型概率回退查找 ---
            for ctx_len in range(max_context_len, -1, -1):
                context = tuple(pos_tags[i - ctx_len:i])
                if context in self.human_ngrams and target_tag in self.human_ngrams[context]:
                    human_prob = self.human_ngrams[context][target_tag]
                    break

            # --- AI模型概率回退查找 ---
            for ctx_len in range(max_context_len, -1, -1):
                context = tuple(pos_tags[i - ctx_len:i])
                if context in self.ai_ngrams and target_tag in self.ai_ngrams[context]:
                    ai_prob = self.ai_ngrams[context][target_tag]
                    break

            human_log_probs.append(math.log(human_prob))
            ai_log_probs.append(math.log(ai_prob))

        return human_log_probs, ai_log_probs

# --- N-gram特征检测器 ---
class NGramDetector(FeatureDetector):
    def __init__(self):
        super().__init__()
        self.n = None
        self.human_ngrams = None
        self.ai_ngrams = None
        self.vocab = None
        self.unk_token = None
        self.tokenizer = None
    def load_databases(self, db_path, tokenizer):
        """加载N-gram数据库"""
        print(f"加载N-gram数据库: {db_path}")
        with open(db_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.n = data['n_model']
        self.vocab = set(data['vocab'])
        self.unk_token = data.get('unk_token', UNK_TOKEN)
        self.tokenizer = tokenizer
        # 反序列化人类N-gram数据库
        self.human_ngrams = defaultdict(lambda: defaultdict(float))
        for context_key, targets in data['human'].items():
            context_tuple = tuple(json.loads(context_key))
            for target, prob in targets.items():
                self.human_ngrams[context_tuple][target] = prob

        # 反序列化AI N-gram数据库
        self.ai_ngrams = defaultdict(lambda: defaultdict(float))
        for context_key, targets in data['ai'].items():
            context_tuple = tuple(json.loads(context_key))
            for target, prob in targets.items():
                self.ai_ngrams[context_tuple][target] = prob

        print(f"N-gram数据库加载完成 (N={self.n})")

    def _map_token_to_vocab(self, token):
        """将词映射到词汇表，对未见词使用UNK"""
        return token if token in self.vocab else self.unk_token

    def compute_features(self, text):
        """计算N-gram特征值，返回(人类模型分数, AI模型分数)"""
        use_word_level = (self.tokenizer is None)
        tokens = get_tokens_final(text, self.tokenizer, use_word_level=use_word_level)
        if not tokens:
            return 0, 0  # 默认中性分数

        # 映射到词汇表
        tokens = [self._map_token_to_vocab(t) for t in tokens]

        human_log_probs = []
        ai_log_probs = []


        # 对每一个可预测的位置计算
        for i in range(self.n - 1, len(tokens)):
            target_word = tokens[i]
            max_context_len = min(self.n - 1, i)

            # 尝试不同长度的上下文，从最长的开始
            human_prob = 0
            ai_prob = 0

            for ctx_len in range(max_context_len, 0, -1):
                context = tuple(tokens[i - ctx_len:i])

                # 获取人类模型预测概率
                if context in self.human_ngrams and target_word in self.human_ngrams[context]:
                    human_prob = self.human_ngrams[context][target_word]

                    break

            # 如果找不到任何上下文，使用一元模型
            if human_prob == 0 and () in self.human_ngrams and target_word in self.human_ngrams[()]:
                human_prob = self.human_ngrams[()][target_word]
                # human_hit_depth = 1

            # 如果仍然是0，使用平滑值
            if human_prob == 0:
                human_prob = 1e-10


            # 对AI模型做同样的处理
            for ctx_len in range(max_context_len, 0, -1):
                context = tuple(tokens[i - ctx_len:i])

                if context in self.ai_ngrams and target_word in self.ai_ngrams[context]:
                    ai_prob = self.ai_ngrams[context][target_word]

                    break

            if ai_prob == 0 and () in self.ai_ngrams and target_word in self.ai_ngrams[()]:
                ai_prob = self.ai_ngrams[()][target_word]


            if ai_prob == 0:
                ai_prob = 1e-10


            # 计算对数似然
            human_log_probs.append(math.log(human_prob))
            ai_log_probs.append(math.log(ai_prob))

        return human_log_probs, ai_log_probs


# --- kNN-LM 语义特征检测器 ---
class KNNLMDetector(FeatureDetector):
    def __init__(self, sbert_model, context_len,target_len, k_neighbors, nprobe, device):
        super().__init__()
        self.sbert_model = sbert_model
        self.context_len = context_len
        self.tgt_len = target_len
        self.k_neighbors = k_neighbors
        self.nprobe = nprobe
        self.device = device
        self.human_tgt_embed_dists = None
        self.ai_tgt_embed_dists = None
        self.index_human = None
        self.index_ai = None
        # self.pca_model = None

    def load_databases(self, db_dir, vocab=None,tokenizer=None):
        """加载kNN-LM数据存储 (PCA + IVFPQ version)"""
        knnlm_subdir = KNNLM_DATSTORE_SUBDIR_TEMPLATE.format(CL=self.context_len,TL=self.tgt_len)
        full_subdir_path = os.path.join(db_dir, knnlm_subdir)

        if not os.path.isdir(full_subdir_path):
            print(f"警告: kNN-LM目录 {full_subdir_path} 不存在。将跳过此特征。")
            return False

        try:
            # 2. 动态查找 PCA 模型以确定维度
            # pca_model_pattern = os.path.join(full_subdir_path, f"*_pca_model_CL{self.context_len}_TL{self.tgt_len}_dim*.pkl")
            # pca_model_files = glob.glob(pca_model_pattern)
            # if not pca_model_files:
            #     raise FileNotFoundError(f"在 {full_subdir_path} 中未找到匹配的PCA模型文件")

            # pca_model_path = pca_model_files[0]
            # print(f"  加载PCA模型: {os.path.basename(pca_model_path)}")
            # self.pca_model = joblib.load(pca_model_path)
            # pca_dim = self.pca_model.n_components_
            feature_dim = self.sbert_model.get_sentence_embedding_dimension()

            print(f"  kNN-LM 特征维度确定为: {feature_dim}")

            # 3. 根据维度构建确切的文件名
            h_idx_fname = KNNLM_FAISS_INDEX_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_HUMAN, CL=self.context_len, TL=self.tgt_len, DIM=feature_dim)
            a_idx_fname = KNNLM_FAISS_INDEX_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_AI, CL=self.context_len, TL=self.tgt_len, DIM=feature_dim)
            h_tgt_fname_npy = KNNLM_TARGET_WORDS_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_HUMAN, CL=self.context_len, TL=self.tgt_len)
            a_tgt_fname_npy = KNNLM_TARGET_WORDS_FILENAME_TEMPLATE.format(PREFIX=KNNLM_DB_PREFIX_AI, CL=self.context_len, TL=self.tgt_len)

            h_idx_path = os.path.join(full_subdir_path, h_idx_fname)
            a_idx_path = os.path.join(full_subdir_path, a_idx_fname)
            h_tgt_path_npy = os.path.join(full_subdir_path, h_tgt_fname_npy)
            a_tgt_path_npy = os.path.join(full_subdir_path, a_tgt_fname_npy)

            # 4. 加载人类数据库
            if os.path.exists(h_idx_path) and os.path.exists(h_tgt_path_npy):
                self.index_human = faiss.read_index(h_idx_path)
                self.human_avg_tgt_embeds = np.load(h_tgt_path_npy)
                print(f"    - 人类 kNN-LM 索引 ({self.index_human.ntotal}条) 和平均嵌入已加载。")
            else:
                print(f"    - (警告) 未找到人类 kNN-LM 索引或嵌入文件。")

            # 5. 加载AI数据库
            if os.path.exists(a_idx_path) and os.path.exists(a_tgt_path_npy):
                self.index_ai = faiss.read_index(a_idx_path)
                self.ai_avg_tgt_embeds = np.load(a_tgt_path_npy)
                print(f"    - AI kNN-LM 索引 ({self.index_ai.ntotal}条) 和平均嵌入已加载。")
            else:
                print(f"    - (警告) 未找到AI kNN-LM 索引或嵌入文件。")

            # 6. 设置 Faiss 参数并将索引移至 GPU (如果需要)
            if self.index_human: self.index_human.nprobe = int(self.nprobe)
            if self.index_ai: self.index_ai.nprobe = int(self.nprobe)

            if self.device == 'cuda' and torch.cuda.is_available():
                print("    - 正在将 Faiss 索引移至 GPU...")
                res = faiss.StandardGpuResources()
                if self.index_human: self.index_human = faiss.index_cpu_to_gpu(res, 0, self.index_human)
                if self.index_ai: self.index_ai = faiss.index_cpu_to_gpu(res, 0, self.index_ai)
                print("      Faiss 索引已成功移至 GPU。")

            print(f"  kNN-LM 数据库加载完成。")
            return True

        except Exception as e:
            print(f"严重警告: 加载 kNN-LM 数据库时发生错误: {e}。将跳过此特征。")
            self.index_human = None
            self.index_ai = None
            self.pca_model = None
            return False

    # @staticmethod
    # def _softmax_weights(x: np.ndarray, axis: int, tau: float = 0.1) -> np.ndarray:
    #     if x.size == 0:
    #         return x
    #     z = x / max(tau, 1e-6)
    #     z_max = np.max(z, axis=axis, keepdims=True)
    #     e = np.exp(z - z_max)
    #     return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)
    @staticmethod
    def _softmax(x: np.ndarray, tau: float = 0.1, axis: int = -1) -> np.ndarray:
        """稳定的、带温度的Softmax函数"""
        if x.size == 0:
            return x
        # 温度缩放
        x = x / max(tau, 1e-6)
        # 减去最大值以保证数值稳定性
        x_max = np.max(x, axis=axis, keepdims=True)
        e_x = np.exp(x - x_max)
        return e_x / (np.sum(e_x, axis=axis, keepdims=True) + 1e-12)

    def _compute_scores_from_embeds(self, context_embeds_pca, target_embeds,
                                tau_ctx: float = 0.05, tau_tgt: float = 0.05):
        if context_embeds_pca.shape[0] == 0:
            return [], []

        # 1. Faiss 搜索 (保持不变，但确保 K 值合理)
        faiss.normalize_L2(context_embeds_pca)
        k = self.k_neighbors
        k_h = min(k, self.index_human.ntotal if self.index_human else 0)
        k_a = min(k, self.index_ai.ntotal if self.index_ai else 0)
        if k_h == 0 and k_a == 0:
            return [], []

        # 2. 批量获取近邻及其分数
        h_sims, h_idx = (self.index_human.search(context_embeds_pca, k_h)) if k_h > 0 else (np.array([]), np.array([]))
        a_sims, a_idx = (self.index_ai.search(context_embeds_pca, k_a)) if k_a > 0 else (np.array([]), np.array([]))

        # 3. 批量获取所有近邻的“平均目标嵌入”
        # h_idx/a_idx 的形状是 (B, K)，其中 B 是批次大小
        # self.human_avg_tgt_embeds 的形状是 (N_db, D)
        # 我们使用高级索引一次性取出所有需要的向量
        if k_h > 0:
            # 结果形状 (B, K_h, D)
            neighbor_h_tgt_embeds = self.human_avg_tgt_embeds[h_idx]
        if k_a > 0:
            # 结果形状 (B, K_a, D)
            neighbor_a_tgt_embeds = self.ai_avg_tgt_embeds[a_idx]

        # 4. 批量计算目标相似度 (查询目标 vs 近邻的平均目标)
        # target_embeds 形状: (B, D) -> (B, 1, D)
        target_embeds_norm = target_embeds / (np.linalg.norm(target_embeds, axis=1, keepdims=True) + 1e-12)
        target_embeds_exp = np.expand_dims(target_embeds_norm, axis=1)

        # 使用 einsum 高效计算批量点积 (余弦相似度)
        if k_h > 0:
            # (B, 1, D) @ (B, D, K_h) -> (B, K_h)
            tgt_sims_h = np.einsum('bid,bkd->bk', target_embeds_exp, neighbor_h_tgt_embeds)
        if k_a > 0:
            # (B, 1, D) @ (B, D, K_a) -> (B, K_a)
            tgt_sims_a = np.einsum('bid,bkd->bk', target_embeds_exp, neighbor_a_tgt_embeds)

        # if k_h > 0:
        #     weights_h = np.exp(h_sims / tau_ctx)
        # if k_a > 0:
        #     weights_a = np.exp(a_sims / tau_ctx)

        # if k_h > 0:
        #     # 权重 (weights_h) 已经是正数, 目标相似度 (tgt_sims_h) 可能为负, 用ReLU处理
        #     scores_h = weights_h * np.exp(tgt_sims_h/tau_tgt)
        # else:
        #     scores_h = np.empty((context_embeds_pca.shape[0], 0))

        # if k_a > 0:
        #     scores_a = weights_a * np.exp(tgt_sims_a/tau_tgt)
        # else:
        #     scores_a = np.empty((context_embeds_pca.shape[0], 0))
        if k_h > 0:
            # h_sims 形状: (B, K_h)
            weights_h = self._softmax(h_sims, tau=tau_ctx, axis=1)
            # weights_h = h_sims
        if k_a > 0:
            # a_sims 形状: (B, K_a)
            weights_a = self._softmax(a_sims, tau=tau_ctx, axis=1)
            #weights_a = a_sims
        # 5. 将目标相似度也处理成类似概率的形式
        # 这里的处理方式可以有多种，一种简单有效的方式是应用一个激活函数（如ReLU）并归一化，
        # 或者直接也用softmax。这里我们用softmax来模拟一个“在给定邻居上下文下，选择当前目标”的概率。
        if k_h > 0:
            # tgt_sims_h 形状: (B, K_h)
            prob_tgt_given_neighbor_h = self._softmax(tgt_sims_h, tau=tau_tgt, axis=1)
        if k_a > 0:
            # tgt_sims_a 形状: (B, K_a)
            prob_tgt_given_neighbor_a = self._softmax(tgt_sims_a, tau=tau_tgt, axis=1)
        if k_h > 0:
            interpolated_prob_h = np.sum(weights_h * prob_tgt_given_neighbor_h, axis=1)
        else:
            interpolated_prob_h = np.zeros(context_embeds_pca.shape[0])

        if k_a > 0:
            interpolated_prob_a = np.sum(weights_a * prob_tgt_given_neighbor_a, axis=1)
        else:
            interpolated_prob_a = np.zeros(context_embeds_pca.shape[0])

        # 步骤 8: 计算“全局尺度”校正因子 (这是关键！)
        # 我们用所有邻居上下文相似度的平均值作为这个尺度的代表
        if k_h > 0:
            # np.mean(h_sims, axis=1) 的形状是 (B,)
            scale_factor_h = np.mean(h_sims, axis=1)
            # ReLU确保尺度因子非负，避免后续问题
            scale_factor_h = np.maximum(scale_factor_h, 0)
        else:
            scale_factor_h = np.zeros(context_embeds_pca.shape[0])

        if k_a > 0:
            scale_factor_a = np.mean(a_sims, axis=1)
            scale_factor_a = np.maximum(scale_factor_a, 0)
        else:
            scale_factor_a = np.zeros(context_embeds_pca.shape[0])

        # 步骤 9: 将尺度因子应用到概率上
        # 最终的似然分数 = 基础概率 * 尺度因子
        final_likelihood_h = np.exp(interpolated_prob_h) * scale_factor_h
        final_likelihood_a = np.exp(interpolated_prob_a) * scale_factor_a

        # if k_h > 0:
        #     # (B, K_h) * (B, K_h) -> (B, K_h), 然后按邻居维度求和 -> (B,)
        #     final_prob_h = np.sum(weights_h * prob_tgt_given_neighbor_h, axis=1)
        # else:
        #     final_prob_h = np.zeros(context_embeds_pca.shape[0])

        # if k_a > 0:
        #     final_prob_a = np.sum(weights_a * prob_tgt_given_neighbor_a, axis=1)
        # else:
        #     final_prob_a = np.zeros(context_embeds_pca.shape[0])
        # 5. 计算综合分数
        # scores_h = h_sims * tgt_sims_h if k_h > 0 else np.empty((context_embeds_pca.shape[0], 0))
        # scores_a = a_sims * tgt_sims_a if k_a > 0 else np.empty((context_embeds_pca.shape[0], 0))

        # 6. 计算权重 (Softmax)
        # 将人类和AI的综合分数合并在一起进行Softmax，以获得全局权重
        # 这使得比较更加直接和公平
        # all_scores = np.concatenate([scores_h, scores_a], axis=1)
        # if all_scores.shape[1] == 0: # 如果没有任何近邻
        #     return (np.log([0.5] * context_embeds_pca.shape[0]),
        #             np.log([0.5] * context_embeds_pca.shape[0]))

        # global_weights = self._softmax_weights(all_scores, axis=1, tau=tau_ctx)

        # # 7. 将全局权重拆分回人类和AI部分，并加总
        # weights_h = global_weights[:, :k_h]
        # weights_a = global_weights[:, k_h:]

        # final_score_h 是这个查询属于人类的总概率贡献
        # final_score_h = np.sum(scores_h, axis=1)
        # # final_score_a 是这个查询属于AI的总概率贡献
        # final_score_a = np.sum(scores_a, axis=1)

        # # 8. 归一化，得到最终的人类/AI概率
        # total_score = final_score_h + final_score_a + 1e-12
        # final_prob_h = final_score_h / total_score
        # final_prob_a = final_score_a / total_score

        # 9. 计算对数概率
        # human_log_probs = np.log(final_prob_h + 1e-9).tolist()
        # ai_log_probs = np.log(final_prob_a + 1e-9).tolist()
        human_log_probs = np.log(final_likelihood_h + 1e-9).tolist()
        ai_log_probs = np.log(final_likelihood_a + 1e-9).tolist()

        return human_log_probs, ai_log_probs



    def compute_features(self, text):
        if not self.index_human or not self.index_ai or not self.pca_model:
            return [0], [0]

        pairs = segment_text_to_knn_lm_pairs(text, self.context_len, self.tgt_len)
        if not pairs:
            return [0], [0]

        ctx_strings = [p[0] for p in pairs]
        tgt_strings = [p[1] for p in pairs]

        # 编码
        query_embeds = self.sbert_model.encode(
            ctx_strings, show_progress_bar=False, convert_to_numpy=True, batch_size=SBERT_ENCODE_BATCH_SIZE
        ).astype('float32')
        target_embeds = self.sbert_model.encode(
            tgt_strings, show_progress_bar=False, convert_to_numpy=True, batch_size=SBERT_ENCODE_BATCH_SIZE
        ).astype('float32')

        # PCA 变换（上下文）
        query_embeds_pca = self.pca_model.transform(query_embeds)

        # 计算分数（内部做了 softmax/余弦/温度）
        return self._compute_scores_from_embeds(query_embeds_pca, target_embeds)


def xgb_tune_with_optuna(
    X, y, device="cpu",
    n_trials: int = 60,
    n_splits: int = 4,
    random_state: int = 42,
    early_stopping_rounds: int = 30,
):
    """
    用 Optuna 在多折 AUC 上调参，返回 最优模型、最优参数、study。
    说明：
      - y 的正类定义为 LABEL_AI（与你的工程一致）
      - 使用 sklearn API + 早停
    """
    # ---- 安全地把 DataFrame 变 np.array
    X = X.values if hasattr(X, "values") else X
    y = np.asarray(y)

    # 正负样本比例（类不平衡时很重要）
    num_pos = float((y == LABEL_AI).sum())
    num_neg = float((y != LABEL_AI).sum())
    scale_pos_weight = (num_neg / (num_pos + 1e-6)) if num_pos > 0 else 1.0

    # 设备选择（自动回退）
    use_gpu = (device == "cuda" and torch.cuda.is_available())
    tree_method = "gpu_hist" if use_gpu else "hist"
    predictor = "gpu_predictor" if use_gpu else "cpu_predictor"
    print(f"使用GPU: {use_gpu}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "device": device,
            "n_estimators": trial.suggest_int("n_estimators", 400, 1200),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1e-1, 8.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 5.0, log=True),
            "max_delta_step": trial.suggest_float("max_delta_step", 0.0, 4.0),
            "scale_pos_weight": scale_pos_weight,  # 不作为搜索变量，直接按比例设置
            "random_state": random_state,
            "early_stopping_rounds": early_stopping_rounds,
            "tree_method": "hist",
            "n_jobs": -1
        }

        aucs = []
        for tr_idx, va_idx in skf.split(X, y):
            X_tr, X_va = X[tr_idx], X[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]

            model = xgb.XGBClassifier(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                verbose=False
            )

            proba = model.predict_proba(X_va)[:, list(model.classes_).index(LABEL_AI)]
            aucs.append(roc_auc_score((y_va == LABEL_AI).astype(int), proba))

        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize")
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    # 固定这些不会在搜索空间里的参数
    best_params.update({
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": tree_method,
        "predictor": predictor,
        "scale_pos_weight": scale_pos_weight,
        "random_state": random_state,
        "early_stopping_rounds": early_stopping_rounds,
        "n_jobs": -1
    })

    # ---- 用最优参数在全训练集"回训"
    # 为了保留早停，再切一小块作内部验证（不会泄漏到你的外部 test）
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.12, random_state=random_state, stratify=y
    )

    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(
        X_fit, y_fit,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    return best_model, best_params, study

# --- 多特征集成检测器 ---
class AITextDetector:
    def __init__(self, db_dir, model_path=None, use_gpu=False,args=None):
        self.db_dir = db_dir
        self.device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        self.vocab = None
        self.detectors = {}
        self.model = None
        self.scaler = None
        self.sbert_model = None # 为kNN-LM准备SBERT模型
        self.feature_names = None
        self.tokenizer = None

        self.nlp = None
        needed_pipes = set()
        if args.build_pos_ngram:
            needed_pipes.add("tagger")
        if args.build_dep_ngram:
            needed_pipes.add("parser")
        if needed_pipes:
            exclude_pipes = ["ner", "lemmatizer", "attribute_ruler"]
            if "tagger" not in needed_pipes:
                exclude_pipes.append("tagger")
            if "parser" not in needed_pipes:
                exclude_pipes.append("parser")
            self.nlp = spacy.load(os.environ.get("SPACY_MODEL", "en_core_web_sm"),
                                 exclude=exclude_pipes)
            print(f"  统一管道已加载，组件: {self.nlp.pipe_names}")

        self._initialize_sbert()
        # 加载词汇表
        self._load_vocab()

        # 初始化并加载各个特征检测器
        self._initialize_detectors(args)

        # 如果提供了模型路径，加载模型
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    def _initialize_sbert(self):
        """初始化SBERT模型和分词器"""
        if not self.sbert_model:
            print(f"加载SBERT模型和分词器: {SBERT_EMBEDDING_MODEL_NAME}...")
            self.sbert_model = SentenceTransformer(SBERT_EMBEDDING_MODEL_NAME, device=self.device)
            self.tokenizer = self.sbert_model.tokenizer
            print("SBERT模型和分词器加载完成。")

    def _cpu_feature_worker(self, detector, text):
        """一个简单的包装器，用于并行执行CPU密集型任务"""
        return detector.compute_features(text)

    def _load_vocab(self):
        """从N-gram数据库中加载共享词汇表"""
        # ngram_files = [f for f in os.listdir(self.db_dir) if f.startswith('ngram_db_') and f.endswith('.json')]
        # if ngram_files:
        #     ngram_path = os.path.join(self.db_dir, ngram_files[0])
        #     print(f"从 {ngram_path} 加载词汇表...")
        #     with open(ngram_path, 'r', encoding='utf-8') as f:
        #         data = json.load(f)
        #     self.vocab = set(data['vocab'])
        #     print(f"词汇表大小: {len(self.vocab)}")
        if self.vocab is None:
            self.vocab = set(self.tokenizer.get_vocab().keys())
            # 确保特殊token在词汇表中
            self.vocab.update([UNK_TOKEN, "<NUM>", CBOW_PADDING_START_TOKEN, CBOW_PADDING_END_TOKEN, SKIPGRAM_PADDING_TOKEN])
            print(f"从SBERT分词器加载词汇表。大小: {len(self.vocab)}")

    def _precompute_and_extract_features_batch(self, all_texts: list[str]):
        """
        1. 预计算所有kNN-LM编码。
        2. 批量提取所有特征。
        返回: 一个列表，每个元素是包含某篇文章所有原始特征(h_probs, a_probs)的字典。
        """
        print("--- 开始两阶段特征提取 ---")

        # --- 阶段一: kNN-LM 全局预计算 ---
        print("  阶段 1: 预计算...")
        all_pos_tags = [None]* len(all_texts)
        all_dep_tags = [None]* len(all_texts)
        if self.nlp:
            print(f"    对 {len(all_texts)} 条文本进行统一的 spaCy 批量处理...")
            # 使用 self.nlp.pipe 进行最高效的批量处理
            # batch_size 可以根据你的内存和文本长度进行调整
            docs = self.nlp.pipe(all_texts, batch_size=256)

            # 从一次处理得到的 doc 对象中同时提取所有需要的特征
            for i, doc in enumerate(tqdm(docs, total=len(all_texts), desc="      提取 spaCy 特征")):
                # 检查标注是否存在，以防某些管道被意外禁用
                if doc.has_annotation("TAG"):
                    all_pos_tags[i] = [token.tag_ for token in doc]
                if doc.has_annotation("DEP"):
                    all_dep_tags[i] = [token.dep_ for token in doc]
        else:
            print("    未配置 spaCy 管道，跳过 POS 和 Dependency 特征预计算。")

        knnlm_detector = next((det for det in self.detectors.values() if isinstance(det, KNNLMDetector)), None)

        precomputed_knn_data = [None] * len(all_texts)
        if knnlm_detector:
            all_ctx_strings, all_tgt_strings, text_indices = [], [], []
            for i, text in enumerate(tqdm(all_texts, desc="    切分文本片段")):
                pairs = segment_text_to_knn_lm_pairs(text, knnlm_detector.context_len, knnlm_detector.tgt_len)
                for ctx, tgt in pairs:
                    all_ctx_strings.append(ctx); all_tgt_strings.append(tgt); text_indices.append(i)

            if all_ctx_strings:
                t0=time.time()
                print(f"    批量编码 {len(all_ctx_strings)} 个上下文/目标对...")
                ctx_embeds = knnlm_detector.sbert_model.encode(all_ctx_strings, batch_size=SBERT_ENCODE_BATCH_SIZE, show_progress_bar=True, convert_to_numpy=True).astype('float32')
                tgt_embeds = knnlm_detector.sbert_model.encode(all_tgt_strings, batch_size=SBERT_ENCODE_BATCH_SIZE, show_progress_bar=True, convert_to_numpy=True).astype('float32')
                #ctx_embeds_pca = knnlm_detector.pca_model.transform(ctx_embeds)
                t1=time.time()
                print(f"    编码耗时{t1-t0:.2f}s")
                print("    组织预计算结果...")
                for i in range(len(all_texts)): precomputed_knn_data[i] = {'ctx_pca': [], 'tgt': []}
                for i, original_text_idx in enumerate(text_indices):
                    precomputed_knn_data[original_text_idx]['ctx_pca'].append(ctx_embeds[i])
                    precomputed_knn_data[original_text_idx]['tgt'].append(tgt_embeds[i])
                for i in range(len(all_texts)):
                    precomputed_knn_data[i]['ctx_pca'] = np.array(precomputed_knn_data[i]['ctx_pca'])
                    precomputed_knn_data[i]['tgt'] = np.array(precomputed_knn_data[i]['tgt'])
        print("  kNN-LM 预计算完成。")

        # --- 阶段二: 提取所有特征 ---
        print("  阶段 2: 提取所有特征...")
        raw_feature_outputs = [{} for _ in all_texts]
        for name, detector in self.detectors.items():
            print(f"    处理特征: {name}")
            for i in tqdm(range(len(all_texts)), desc=f"      计算 {name} 分数", leave=True):
                if isinstance(detector, KNNLMDetector):
                    if precomputed_knn_data[i]:
                        knn_data = precomputed_knn_data[i]
                        if knn_data['ctx_pca'].shape[0] > 0:
                            h_probs, a_probs = detector._compute_scores_from_embeds(knn_data['ctx_pca'], knn_data['tgt'])
                        else: h_probs, a_probs = [], []
                    else: h_probs, a_probs = [], []

                elif isinstance(detector, POSNgramDetector):
                    if all_pos_tags[i]:
                        h_probs, a_probs = detector.compute_features(all_pos_tags[i])

                elif isinstance(detector, DependencyNgramDetector):
                    if all_dep_tags[i]:
                        h_probs, a_probs = detector.compute_features(all_dep_tags[i])
                else:
                    h_probs, a_probs = detector.compute_features(all_texts[i])

                raw_feature_outputs[i][name] = (h_probs, a_probs)

        print("--- 所有特征原始值提取完成 ---")
        return raw_feature_outputs
    def _initialize_detectors(self, args):
        """
        修改后的初始化方法：
        不再使用循环，而是根据命令行参数直接加载指定的数据库。
        """
        print("初始化特征检测器...")
        db_dir = self.db_dir

        # 检查是否需要加载SBERT模型 (为kNN-LM)
        if args.build_knnlm and not self.sbert_model:
            print(f"检测到kNN-LM构建请求，加载SBERT模型: {SBERT_EMBEDDING_MODEL_NAME}...")
            self.sbert_model = SentenceTransformer(SBERT_EMBEDDING_MODEL_NAME, device=self.device)

        # --- 在 AITextDetector._initialize_detectors 方法内部，适当位置（例如，在加载word_ngram之后）添加 ---
        # 5. 加载POS N-gram检测器


        # 1. 加载N-gram检测器
        if args.build_ngram:
            f = os.path.join(db_dir, WORD_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.ngram_n, MF=args.min_vocab_freq))
            if os.path.exists(f):
                try:
                    detector = NGramDetector()
                    detector.load_databases(f, self.tokenizer)
                    self.detectors[f'ngram_n{detector.n}'] = detector
                except Exception as e:
                    print(f"警告: 加载N-gram库 {f} 失败: {e}")

        # 1.5. 加载词级别N-gram检测器
        if args.build_word_ngram:
            f = os.path.join(db_dir, f"word_{WORD_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.word_ngram_n, MF=args.min_vocab_freq)}")
            if os.path.exists(f):
                try:
                    detector = NGramDetector()
                    detector.load_databases(f, None)  # 词级别分词不需要tokenizer
                    self.detectors[f'word_ngram_n{detector.n}'] = detector
                except Exception as e:
                    print(f"警告: 加载词级别N-gram库 {f} 失败: {e}")

        if args.build_pos_ngram:
            f = os.path.join(db_dir, POS_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.pos_ngram_n))
            if os.path.exists(f):
                try:
                    detector = POSNgramDetector()
                    detector.load_databases(f) # 此检测器不依赖外部词汇表或分词器
                    self.detectors[f'pos_ngram_n{detector.n}'] = detector
                except Exception as e:
                    print(f"警告: 加载POS N-gram库 {f} 失败: {e}")

        # 加载Dependency N-gram检测器
        if args.build_dep_ngram:
            f = os.path.join(db_dir, DEP_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.dep_ngram_n))
            if os.path.exists(f):
                try:
                    detector = DependencyNgramDetector()
                    detector.load_databases(f)
                    self.detectors[f'dep_ngram_n{detector.n}'] = detector
                except Exception as e:
                    print(f"警告: 加载Dependency N-gram库 {f} 失败: {e}")


        # 4. 加载kNN-LM检测器
        if args.build_knnlm:
            knnlm_subdir = os.path.join(db_dir, KNNLM_DATSTORE_SUBDIR_TEMPLATE.format(CL=args.knn_lm_context_len,TL=args.knn_lm_target_len))
            if os.path.isdir(knnlm_subdir):
                try:
                    k, nprobe = 4, 8 # 可调参数
                    detector = KNNLMDetector(self.sbert_model, args.knn_lm_context_len,args.knn_lm_target_len, k, nprobe, self.device)
                    if detector.load_databases(db_dir, self.vocab, self.tokenizer):
                         self.detectors[f'knnlm_CL{args.knn_lm_context_len}'] = detector
                except Exception as e:
                    print(f"警告: 加载kNN-LM库 {knnlm_subdir} 失败: {e}")

        print(f"已加载的检测器: {list(self.detectors.keys())}")

    def extract_features(self, text):
        """从文本中提取所有特征"""
        features = {}
        def get_stats(data_list):
            if np.size(data_list) == 0:
                return 0.0, 0.0, 0.0, 0.0
            arr = np.array(data_list)
            mean = np.mean(arr)
            std = np.std(arr)
            q1 = np.percentile(arr, 25)
            q3 = np.percentile(arr, 75)
            return mean, std, q1, q3

        for name, detector in self.detectors.items():
            human_log_probs, ai_log_probs = detector.compute_features(text)
            if not human_log_probs or not ai_log_probs:
                continue
            # 为对数似然比序列计算统计特征
            log_ratios = np.array(ai_log_probs) - np.array(human_log_probs)
            r_mean, r_std, r_q1, r_q3 = get_stats(log_ratios)
            features[f"{name}_ratio_mean"] = r_mean

                        # 新增: 计算KL散度特征
            # 1. 将对数概率转换为概率
            p_human = np.exp(human_log_probs)
            p_ai = np.exp(ai_log_probs)

            # 2. 归一化，使其成为概率分布 (和为1)
            p_human_norm = p_human / p_human.sum()
            p_ai_norm = p_ai / p_ai.sum()

            # 3. 计算KL散度 D_KL(P || Q) = sum(P(x) * log(P(x)/Q(x)))
            # 使用scipy.stats.entropy(pk, qk)计算
            kl_human_vs_ai = entropy(p_human_norm, p_ai_norm)
            kl_ai_vs_human = entropy(p_ai_norm, p_human_norm)

            # features[f"{name}_kl_human_ai"] = kl_human_vs_ai
            # features[f"{name}_kl_ai_human"] = kl_ai_vs_human
        return features


    def train(self, human_texts, ai_texts, model_save_path=None):
        """使用训练数据训练模型"""
        all_texts = human_texts + ai_texts
        all_labels = [LABEL_HUMAN] * len(human_texts) + [LABEL_AI] * len(ai_texts)

        # 1. 一次性完成所有特征的提取
        raw_feature_outputs = self._precompute_and_extract_features_batch(all_texts)

        # 2. 将原始输出转换为最终的特征向量 (计算log-ratio的统计量)
        print("将原始输出转换为最终特征向量...")
        X = []
        y = all_labels

        # 动态确定特征名称
        self.feature_names = []
        for name in self.detectors.keys():
            self.feature_names.append(f"{name}_ratio_mean")

            #self.feature_names.append(f"{name}_ratio_std")

        def get_stats(data_list):
            if np.size(data_list) == 0: return 0.0, 0.0, 0.0, 0.0
            arr = np.array(data_list); mean = np.mean(arr); std = np.std(arr)
            q1 = np.percentile(arr, 25); q3 = np.percentile(arr, 75); return mean, std, q1, q3

        for feature_dict in tqdm(raw_feature_outputs, desc="  计算特征统计量"):
            final_feature_vector = []
            for name in self.detectors.keys(): # 保持顺序
                human_log_probs, ai_log_probs = feature_dict.get(name, ([], []))
                log_ratios = np.array(ai_log_probs) - np.array(human_log_probs) if human_log_probs and ai_log_probs else []
                mean, std, _, _ = get_stats(log_ratios)
                final_feature_vector.append(mean)
                #final_feature_vector.append(std)

            X.append(final_feature_vector)

        # --- 后续的训练逻辑保持不变 ---
        X_df = pd.DataFrame(X, columns=self.feature_names)
        y_train = np.array(y)

        print(f"训练集大小: {len(X_df)}")

        print("对特征进行归一化...")
        self.scaler = StandardScaler()
        X_train_df = pd.DataFrame(self.scaler.fit_transform(X_df), columns=self.feature_names)
        X_train_final, X_val, y_train_final, y_val = train_test_split(
            X_train_df, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        print("训练模型...")
        print("用 Optuna 开始调参 (XGBoost)…")
        self.model, best_params, study = xgb_tune_with_optuna(
            X_train_df.values, y_train,
            device=self.device,
            n_trials=60,          # 可按时间预算调大/调小
            n_splits=4,
            random_state=42,
            early_stopping_rounds=30,
        )
        print("最优参数：", best_params)
        print("最优 study AUC：", study.best_value)


        # 计算训练集 AUC/Acc 作为参考
        proba_train = self.model.predict_proba(X_train_df.values)[:, list(self.model.classes_).index(LABEL_AI)]
        from sklearn.metrics import roc_auc_score, accuracy_score
        auc_train = roc_auc_score((y_train==LABEL_AI).astype(int), proba_train)
        acc_train = accuracy_score(y_train, self.model.predict(X_train_df.values))
        print(f"训练集 AUC={auc_train:.6f}, ACC={acc_train:.4f}")

        if self.feature_names:
            importances = self.model.feature_importances_
            print("特征重要性:")
            for name, importance in sorted(zip(self.feature_names, importances), key=lambda x: x[1], reverse=True):
                print(f"  {name}: {importance:.4f}")

        if model_save_path:
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            print(f"保存模型和归一化参数到 {model_save_path}...")
            joblib.dump({'model': self.model, 'scaler': self.scaler, 'feature_names': self.feature_names}, model_save_path)
            print("模型与归一化参数保存完成")


        return auc_train, self.feature_names, X, y

    def load_model(self, model_path):
        """加载训练好的模型"""
        print(f"从 {model_path} 加载模型和归一化器...")
        data = joblib.load(model_path)
        if isinstance(data, dict) and 'model' in data and 'scaler' in data:
            self.model = data['model']
            self.scaler = data['scaler']
            self.feature_names = data['feature_names']
            print("模型和归一化器加载完成")

    def predict(self, text):
        if not self.model:
            # 在实验流程中，模型必定存在。若不存在则应报错。
            raise RuntimeError("模型未加载或训练。在测试前请确保模型已加载。")

        if not isinstance(text, str) or not text.strip():
            print("警告: 空文本")
            return 0.5 # 对空文本返回一个中性概率

        # 提取特征并塑形以供模型使用
        features = self.extract_features(text)
        if self.feature_names:
            feature_vector_list = [features.get(name, 0.0) for name in self.feature_names]
        else:
            feature_vector_list = list(features.values())

        feature_vector = np.array(feature_vector_list).reshape(1, -1)
        if self.scaler:
            feature_vector = pd.DataFrame(feature_vector, columns=self.feature_names)
            feature_vector = self.scaler.transform(feature_vector)
            # 使用模型预测概率
        # predict_proba的输出顺序由 self.model.classes_ 决定
        if self.feature_names:
            predict_df = pd.DataFrame(feature_vector, columns=self.feature_names)
            probs = self.model.predict_proba(predict_df)[0]
        else:
            print("警告: 未加载特征名称")
            probs = self.model.predict_proba(feature_vector)[0]

        # 找到AI标签(LABEL_AI=0)在模型类别中的索引
        try:
            ai_class_index = list(self.model.classes_).index(LABEL_AI)
            return probs[ai_class_index]
        except ValueError:
            # 这是一个不太可能发生的边缘情况，即模型训练时从未见过AI样本
            return 0.5

    def _get_ngram_explanation_data(self, detector: 'NGramDetector', text: str) -> tuple[list[str], list[Optional[float]]]:
        """Returns the native tokens and LLRs for any NGram-based detector."""
        use_word_level = (detector.tokenizer is None)
        tokens = get_tokens_final(text, detector.tokenizer, use_word_level=use_word_level)
        if not tokens:
            return [], []

        tokens_mapped = [detector._map_token_to_vocab(t) for t in tokens]
        n = detector.n
        llrs = [None] * len(tokens)

        # This re-computation is slightly inefficient but ensures correctness for explanation
        human_log_probs, ai_log_probs = detector.compute_features(text)

        for i in range(len(human_log_probs)):
            token_idx = i + n - 1
            if token_idx < len(llrs):
                llrs[token_idx] = ai_log_probs[i] - human_log_probs[i]

        return tokens, llrs

    def _get_syntactic_explanation_data(self, detector: Union['POSNgramDetector', 'DependencyNgramDetector'], doc) -> tuple[list[str], list[Optional[float]]]:
        """Returns spaCy tokens and LLRs for POS or Dependency features."""
        if not doc:
            return [], []

        tokens = [token.text for token in doc]
        n = detector.n
        llrs = [None] * len(tokens)

        if isinstance(detector, POSNgramDetector) and doc.has_annotation("TAG"):
            sequences = [token.tag_ for token in doc]
        elif isinstance(detector, DependencyNgramDetector) and doc.has_annotation("DEP"):
            sequences = [token.dep_ for token in doc]
        else:
            return tokens, llrs # Return tokens with no scores if data is missing

        human_log_probs, ai_log_probs = detector.compute_features(sequences)

        for i in range(len(human_log_probs)):
            token_idx = i + n - 1
            if token_idx < len(llrs):
                llrs[token_idx] = ai_log_probs[i] - human_log_probs[i]

        return tokens, llrs

    def _get_knnlm_explanation_data(self, detector: 'KNNLMDetector', text: str) -> list[tuple[str, str, float]]:
        """
        MODIFIED: Returns structured data for kNN-LM: a list of (context, target, llr) tuples.
        This structure is ideal for the new "continuous flow" visualization.
        """
        pairs = segment_text_to_knn_lm_pairs(text, detector.context_len, detector.tgt_len)
        if not pairs:
            return []

        ctx_strings = [p[0] for p in pairs]
        tgt_strings = [p[1] for p in pairs]

        query_embeds = detector.sbert_model.encode(ctx_strings, show_progress_bar=False, convert_to_numpy=True).astype('float32')
        target_embeds = detector.sbert_model.encode(tgt_strings, show_progress_bar=False, convert_to_numpy=True).astype('float32')
        human_log_probs, ai_log_probs = detector._compute_scores_from_embeds(query_embeds, target_embeds)

        explanation_data = []
        for i, pair in enumerate(pairs):
            context_str = pair[0]
            target_str = pair[1]
            llr = ai_log_probs[i] - human_log_probs[i]
            explanation_data.append((context_str, target_str, llr))

        return explanation_data


    # --- COMPLETELY REWRITTEN EXPLAIN METHOD ---

    def explain(self, text: str, output_html_path: str = "explain_reports/") -> str:
        """
        Generates SEPARATE, self-contained HTML files for each feature's explanation heatmap.
        The `output_html_path` is treated as a directory to save the reports in.
        Returns the path to the output directory.
        """
        if not self.model:
            raise RuntimeError("Cannot explain without a loaded model.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text for explanation cannot be empty.")

        print("--- Generating separate explanation HTML file for each feature ---")

        doc = self.nlp(text) if self.nlp else None

        # --- Define HTML Boilerplate (used for every file) ---
        html_head_and_style = [
            "<!DOCTYPE html>",
            "<html lang='en'><head><meta charset='utf-t'><title>Feature Explanation Report</title>",
            "<style>",
            "body{font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; margin: 0; padding: 20px; background-color: #ffffff;}",
            "h2{color:#212529; text-align: center; margin-bottom: 20px;}",
            "h3{color:#495057; border-bottom:1px solid #dee2e6; padding-bottom:8px; margin-top: 0;}",
            ".container{background-color:#f8f9fa; padding: 20px; border-radius:8px; margin-bottom:20px; border: 1px solid #e9ecef;}",
            ".heatmap{line-height:2.0; font-size:16px;}",
            ".tok{display:inline-block; margin:2px 1px; padding:3px 6px; border-radius:4px; transition: all 0.2s ease-in-out;}",
            ".tok:hover{transform: scale(1.05); box-shadow: 0 0 5px rgba(0,0,0,0.2);}",
            ".knnlm-context{color: #212529;}",
            ".legend{margin: 0 auto 25px auto; font-size:14px; display:flex; align-items:center; justify-content:center; width: fit-content;}",
            ".grad{width:200px; height:12px; margin:0 10px; border-radius:3px; background:linear-gradient(90deg, #3366CC 0%, white 50%, #C28813 100%); border:1px solid #ccc;}",
            "</style></head>"
        ]

        html_legend = [
            "<div class='legend'>",
            "<span style='color:#3366CC;font-weight:bold;'>More Human-like</span>",
            "<div class='grad'></div>",
            "<span style='color:#C28813;font-weight:bold;'>More AI-like</span>",
            "</div>"
        ]

        # --- Define Rendering Helpers (now append to a passed list) ---
        def render_token_heatmap(html_list: list, title: str, tokens: list[str], llrs: list[Optional[float]]):
            html_list.append(f"<div class='container'><h3>{title}</h3><div class='heatmap'>")
            valid_llrs = [v for v in llrs if v is not None]
            if not valid_llrs:
                html_list.append("<p><i>(No data available for this feature)</i></p></div></div>")
                return
            max_abs = max(abs(v) for v in valid_llrs) if valid_llrs else 1.0
            for token, llr in zip(tokens, llrs):
                safe_tok = (token or "").replace("<", "&lt;").replace(">", "&gt;")
                bg_color, text_color = "transparent", "#212529"
                if llr is not None:
                    alpha = min(1.0, (abs(llr) / max_abs)**0.7)
                    color_hex = "#C28813" if llr >= 0 else "#3366CC"
                    r, g, b = int(color_hex[1:3], 16), int(color_hex[3:5], 16), int(color_hex[5:7], 16)
                    bg_color = f"rgba({r},{g},{b},{alpha:.3f})"
                    if alpha > 0.6: text_color = "#ffffff"
                html_list.append(f"<span class='tok' style='background-color:{bg_color}; color:{text_color};'>{safe_tok}</span> ")
            html_list.append("</div></div>")

        def render_knnlm_continuous_heatmap(html_list: list, title: str, explanation_data: list[tuple[str, str, float]]):
            html_list.append(f"<div class='container'><h3>{title}</h3><div class='heatmap'>")
            if not explanation_data:
                html_list.append("<p><i>(No data available for this feature)</i></p></div></div>")
                return
            max_abs = max(abs(llr) for _, _, llr in explanation_data) if explanation_data else 1.0
            first_context, _, _ = explanation_data[0]
            html_list.append(f"<span class='tok knnlm-context'>{first_context.replace('<', '&lt;')}</span>")
            for _, target, llr in explanation_data:
                safe_target = target.replace("<", "&lt;").replace(">", "&gt;")
                alpha = min(1.0, (abs(llr) / max_abs)**0.7)
                color_hex = "#C28813" if llr >= 0 else "#3366CC"
                r, g, b = int(color_hex[1:3], 16), int(color_hex[3:5], 16), int(color_hex[5:7], 16)
                bg_color = f"rgba({r},{g},{b},{alpha:.3f})"
                text_color = "#ffffff" if alpha > 0.6 else "#212529"
                html_list.append(f"<span class='tok' style='background-color:{bg_color}; color:{text_color};'> {safe_target}</span>")
            html_list.append("</div></div>")

        # --- Setup output directory ---
        output_dir = output_html_path
        os.makedirs(output_dir, exist_ok=True)

        # --- Main Generation Loop: Create one file per detector ---
        for name, detector in self.detectors.items():

            # Start a fresh list for the current HTML file's content
            current_file_html_parts = []
            current_file_html_parts.extend(html_head_and_style)
            current_file_html_parts.append("<body>")
            # current_file_html_parts.append(f"<h2>Explanation Report</h2>")
            current_file_html_parts.extend(html_legend)
            name = name.replace('_ratio_mean', '').replace('knnlm', 'semantic').replace("_n5","").replace("","")
            title = f"Feature: {name}"

            if isinstance(detector, KNNLMDetector):

                explanation_data = self._get_knnlm_explanation_data(detector, text)
                render_knnlm_continuous_heatmap(current_file_html_parts, title, explanation_data)
            else:
                tokens, llrs = [], []
                if isinstance(detector, NGramDetector):

                    tokens, llrs = self._get_ngram_explanation_data(detector, text)
                elif isinstance(detector, (POSNgramDetector, DependencyNgramDetector)):

                    if not doc:
                        print(f"    Skipping {name}, spaCy doc not available.")
                        continue
                    tokens, llrs = self._get_syntactic_explanation_data(detector, doc)

                render_token_heatmap(current_file_html_parts, title, tokens, llrs)

            # Finalize and write the file
            current_file_html_parts.append("</body></html>")
            html_content = "".join(current_file_html_parts)

            # Sanitize name for use in filename
            safe_filename = name.replace(" ", "_").replace("/", "_")
            file_path = os.path.join(output_dir, f"explain_{safe_filename}.html")

            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"  Successfully generated report: {file_path}")

        print(f"\nAll explanation reports saved in directory: {output_dir}")
        return output_dir


# --- 新增：训练和测试主函数 ---
def train_detector(db_dir, train_file, model_save_path, use_gpu=False):
    """训练AI文本检测器"""
    # 加载训练数据
    with open(train_file, 'r', encoding='utf-8') as f:
        training_data = json.load(f)
    human_texts = [item["text"] for item in training_data if item.get("label") == LABEL_HUMAN and item.get("text")]
    ai_texts = [item["text"] for item in training_data if item.get("label") == LABEL_AI and item.get("text")]
    print(f"加载了 {len(human_texts)} 篇人类文本, {len(ai_texts)} 篇AI文本。")

    # 初始化检测器
    detector = AITextDetector(db_dir, use_gpu=use_gpu)

    # 训练模型
    _, feature_names, X, y = detector.train(human_texts, ai_texts, model_save_path)

    # 新增: 调用可视化函数
    if feature_names and X is not None and y is not None:
        visualize_feature_distribution_kde(feature_names, X, y, model_save_path, mode="train")

def visualize_feature_distribution_kde(feature_names, X, y, output_location, mode):
    """
    使用重叠的核密度估计图(KDE)可视化特征分布。
    (Version 3: 单行布局, 自定义顺序, 简化标题, 全局图例)
    """
    print("生成单行特征分布核密度估计图...")

    # 1. 准备数据 (不变)
    df = pd.DataFrame(X, columns=feature_names)
    df['label'] = pd.Series(y).map({LABEL_AI: 'AI', LABEL_HUMAN: 'Human'})

    # --- MODIFICATION 1: 自定义特征绘图顺序 ---
    # 定义您想要的特征类别顺序
    desired_order_prefixes = [
        "ngram",
        "pos_ngram",
        "dep_ngram",
        "knnlm"
    ]

    sorted_feature_names = []
    # 按照您定义的顺序来排列特征
    for prefix in desired_order_prefixes:
        for name in feature_names:
            if name.startswith(prefix):
                sorted_feature_names.append(name)


    # 2. 设置图表样式和颜色 (不变)
    sns.set_theme(style="whitegrid")
    palette = {'AI': '#f9cb7c', 'Human': '#99ccff'}

    # --- MODIFICATION 2: 强制单行布局 ---
    num_features = len(sorted_feature_names)
    n_rows = 1
    n_cols = num_features

    # 动态调整图形宽度以适应所有子图
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4), squeeze=False)
    # 由于是单行，我们直接使用 axes[0]
    axes_flat = axes[0]

    handles, labels = None, None

    # 4. 循环为每个特征绘图 (现在使用排序后的列表)
    for i, feature in enumerate(sorted_feature_names):
        ax = axes_flat[i]
        show_legend_on_this_ax = (i == 0)
        sns.kdeplot(
            data=df,
            x=feature,
            hue='label',
            palette=palette,
            fill=True,
            common_norm=False,
            alpha=0.6,
            linewidth=2,
            ax=ax,
            legend=False
        )


        clean_title = feature.replace('_ratio_mean', '').replace('knnlm', 'semantic').replace("_n5","").replace("_CL4","")
        ax.set_title(clean_title, fontsize=18, weight='bold', pad=15)

        ax.set_xlabel('Log-Likelihood Ratio', fontsize=14)
        ax.set_ylabel('Density', fontsize=14)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        ax.grid(axis='x', linestyle=':', alpha=0.5)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=palette['AI'], label='AI'),
        Patch(facecolor=palette['Human'], label='Human')
    ]

    # 2. 将这些元素绘制成一个全局图例
    fig.legend(
        handles=legend_elements,
        loc='upper center',         # 将图例框的“上中部”作为锚点
        bbox_to_anchor=(0.5, 0.08),  # 将锚点放在图窗底部中心 (x=50%, y=8%)
        ncol=len(legend_elements),  # 关键: 设置列数等于元素数，强制其水平排列
        frameon=False,              # 去掉边框，看起来更简洁
        fontsize=14
    )
    # --- 修正结束 ---

    plt.tight_layout(rect=[0, 0.08, 1, 1])


    if output_location:
        if os.path.isdir(output_location):
            output_dir = output_location
        else:
            output_dir = os.path.dirname(output_location)

        plot_save_path = os.path.join(output_dir, f"feature_distribution_{mode}_kde.png")
        os.makedirs(output_dir, exist_ok=True) # 确保目录存在

        print(f"保存单行特征分布图到 {plot_save_path}...")
        plt.savefig(plot_save_path, dpi=500, bbox_inches='tight')
        print("图表保存完成。")

    plt.close(fig)

def visualize_feature_distribution(feature_names, X, y, output_location, mode):
    """可视化并保存特征分布图"""
    print("生成特征分布可视化图...")
    df = pd.DataFrame(X, columns=feature_names)
    df['label'] = y
    df['label'] = df['label'].map({LABEL_HUMAN: 'Human', LABEL_AI: 'AI'})

    # 计算需要的图表行数
    num_features = len(feature_names)
    n_cols = 2
    n_rows = (num_features + 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten()

    for i, feature in enumerate(feature_names):
        sns.boxplot(x='label', y=feature, data=df, ax=axes[i])
        axes[i].set_title(f'Distribution of {feature}')
        axes[i].set_xlabel('Text Source')
        axes[i].set_ylabel('Feature Value')

    # 隐藏多余的子图
    for i in range(num_features, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()

    # 确定保存路径
    if output_location:
        if os.path.isdir(output_location):
            output_dir = output_location
        else:
            output_dir = os.path.dirname(output_location)

        plot_save_path = os.path.join(output_dir, f"feature_distribution_{mode}.png")
        os.makedirs(output_dir, exist_ok=True) # 确保目录存在

        print(f"保存特征分布图到 {plot_save_path}...")
        plt.savefig(plot_save_path)
        print("图表保存完成。")

    plt.close()

# def test_detector(db_dir, model_path, test_data_file, use_gpu=False):
#     """使用训练好的模型测试文本"""
#     # 加载测试数据
#     print(f"从 {test_data_file} 加载测试文本...")
#     texts = []
#     labels = []

#     with open(test_data_file, 'r', encoding='utf-8') as f:
#         test_data = json.load(f)
#     texts = [item["text"] for item in test_data]
#     labels = [item["label"] for item in test_data]

#     print(f"测试样本数量: {len(texts)}")

#     # 初始化检测器并加载模型
#     detector = AITextDetector(db_dir, model_path=model_path, use_gpu=use_gpu)

#     # 预测并评估
#     correct = 0
#     results = []
#     X_test = []
#     y_test = []
#     feature_names = None

#     for text, true_label in tqdm(zip(texts, labels), desc="测试进行中", total=len(texts)):
#         # 提取特征
#         features = detector.extract_features(text)
#         feature_vector = list(features.values())
#         if feature_names is None:
#             feature_names = list(features.keys())
#         X_test.append(feature_vector)
#         y_test.append(true_label)

#         result = detector.predict(text)
#         pred_label = LABEL_HUMAN if result['prediction'] == 'human' else LABEL_AI

#         if pred_label == true_label:
#             correct += 1

#         results.append({
#             'text': text[:100] + '...' if len(text) > 100 else text,
#             'true_label': 'human' if true_label == LABEL_HUMAN else 'ai',
#             'pred_label': result['prediction'],
#             'human_prob': result['human_prob'],
#             'ai_prob': result['ai_prob']
#         })

#     accuracy = correct / len(texts) if texts else 0
#     print(f"测试准确率: {accuracy:.4f}")

#     # 新增：可视化测试集特征分布
#     if feature_names and X_test and y_test:
#         visualize_feature_distribution(feature_names, np.array(X_test), np.array(y_test), model_path, mode="test")

#     return accuracy, results

def build_databases_task(args, human_texts, ai_texts):
    """封装的数据库构建任务"""
    print_title("步骤 1: 构建数据库")

    os.makedirs(args.db_path, exist_ok=True)

    print(f"  加载SBERT模型 ({SBERT_EMBEDDING_MODEL_NAME}) 以获取共享词汇表...")
    try:
        sbert_model = SentenceTransformer(SBERT_EMBEDDING_MODEL_NAME)
        tokenizer = sbert_model.tokenizer
        vocab = set(tokenizer.get_vocab().keys())
        # 确保特殊token在词汇表中，以防万一
        vocab.update([UNK_TOKEN, "<NUM>", CBOW_PADDING_START_TOKEN, CBOW_PADDING_END_TOKEN, SKIPGRAM_PADDING_TOKEN])
        print(f"  SBERT词汇表加载完成。大小: {len(vocab)}")
        del sbert_model # 释放模型内存，因为此函数后续不再需要它
    except Exception as e:
        print(f"错误: 无法加载SBERT模型或其词汇表: {e}")
        print("请检查网络连接或sentence-transformers库安装。")
        return

    if args.build_ngram:
        print(f"\n--- 构建N-gram数据库 (N={args.ngram_n}) ---")
        ngram_db = NGramDatabaseWithBackoff(n=args.ngram_n, smooth=args.ngram_smooth, shared_vocab=vocab,tokenizer=tokenizer)
        ngram_db.build_databases(human_texts, ai_texts)
        db_path = os.path.join(args.db_path, WORD_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.ngram_n, MF=args.min_vocab_freq))
        ngram_db.save_databases(db_path)

    if args.build_pos_ngram:
        print(f"\n--- 构建词性N-gram数据库 (N={args.pos_ngram_n}) ---")
        nlp_pos = spacy.load(os.environ.get("SPACY_MODEL", "en_core_web_sm"),
                             exclude=["parser", "ner", "lemmatizer", "attribute_ruler"])
        print(f"      POS 专用管道: {nlp_pos.pipe_names}")
        pos_vocab = set(nlp_pos.get_pipe("tagger").labels)

        print(f"      POS标签词汇表构建完成，共 {len(pos_vocab)} 个唯一标签。")

        pos_ngram_db = POSNGramDatabaseBuilder(
            n=args.pos_ngram_n,
            smooth=args.ngram_smooth,
            shared_vocab=pos_vocab,
            nlp_processor = nlp_pos
        )
        pos_ngram_db.build_databases(human_texts, ai_texts)
        db_path = os.path.join(args.db_path, POS_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.pos_ngram_n))
        pos_ngram_db.save_databases(db_path)
        del nlp_pos

    if args.build_word_ngram:
        print(f"\n--- 构建词级别N-gram数据库 (N={args.word_ngram_n}) ---")
        # 为词级别N-gram构建词汇表
        word_vocab = set()
        for text in human_texts + ai_texts:
            tokens = get_tokens_final(text, tokenizer=None, use_word_level=True)
            word_vocab.update(tokens)
        word_vocab.update([UNK_TOKEN, "<NUM>"])

        ngram_db = NGramDatabaseWithBackoff(n=args.word_ngram_n, smooth=args.ngram_smooth, shared_vocab=word_vocab, tokenizer=None)
        ngram_db.build_databases(human_texts, ai_texts)
        db_path = os.path.join(args.db_path, f"word_{WORD_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.word_ngram_n, MF=args.min_vocab_freq)}")
        ngram_db.save_databases(db_path)


    if args.build_dep_ngram:
        print(f"\n--- 构建依存关系N-gram数据库 (N={args.dep_ngram_n}) ---")
        print("      加载仅包含 'parser' 的专用 spaCy 模型...")
        # 只保留 tok2vec (parser 依赖它) 和 parser
        nlp_dep = spacy.load(os.environ.get("SPACY_MODEL", "en_core_web_sm"),
                             exclude=["tagger", "ner", "lemmatizer", "attribute_ruler"])
        print(f"      Dependency 专用管道: {nlp_dep.pipe_names}")
        dep_vocab = set(nlp_dep.get_pipe("parser").labels)
        print(f"     使用spacy模型依存关系标签集,大小{len(dep_vocab)}")
        dep_ngram_db = DependencyNgramDatabaseBuilder(
            n=args.dep_ngram_n,
            smooth=args.ngram_smooth,
            shared_vocab=dep_vocab,
            nlp_processor=nlp_dep
        )
        dep_ngram_db.build_databases(human_texts, ai_texts)
        db_path = os.path.join(args.db_path, DEP_NGRAM_DB_FILENAME_TEMPLATE.format(N=args.dep_ngram_n))
        dep_ngram_db.save_databases(db_path)

    if args.build_knnlm:
        print(f"\n--- 构建kNN-LM数据库 (CL={args.knn_lm_context_len}) ---")
        device = 'cuda' if args.use_gpu and torch.cuda.is_available() else 'cpu'
        sbert_model = SentenceTransformer(SBERT_EMBEDDING_MODEL_NAME, device=device)
        sbert_model.to(device)
        knnlm_db = KNNLMSemanticBuilder(
            sbert_model=sbert_model,
            context_len=args.knn_lm_context_len,
            tgt_len=args.knn_lm_target_len,
            pca_dim=args.knn_lm_pca_dim,
            ivfpq_m=args.knn_lm_ivfpq_m,
            device=device
        )
        knnlm_db.build_databases(human_texts, ai_texts)
        knnlm_db.save_databases(args.db_path)

    print("\n--- 所有数据库构建完成 ---")

def train_classifier_task(args, human_texts, ai_texts):
    """封装的分类器训练任务"""
    print_title("步骤 2: 训练分类器")
    detector = AITextDetector(args.db_path, use_gpu=args.use_gpu,args=args)
    _, feature_names, X, y = detector.train(human_texts, ai_texts, args.model_path)
    if feature_names and X and y:
        visualize_feature_distribution_kde(feature_names, np.array(X), np.array(y), args.model_path, "train")

    print("分类器训练完成。")

def test_detector_task(args,test_file_path):
    """
    修改后的测试函数，用于计算和保存标准化指标。
    """
    print_title("步骤 3: 在数据集上测试")
    print(f"  加载模型: {args.model_path}")
    print(f"  测试数据: {test_file_path}")

    detector = AITextDetector(args.db_path, model_path=args.model_path, use_gpu=args.use_gpu,args=args)

    with open(test_file_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_human_data = [item for item in test_data if item['label'] == 'human' and item.get("text")]
    test_llm_data = [item for item in test_data if item['label'] == 'llm' and item.get("text")]
    test_human_data = test_human_data[:]
    test_llm_data = test_llm_data[:]
    test_data = test_human_data + test_llm_data

    all_texts = [item['text'] for item in test_data]
    all_true_labels = [item['label'] for item in test_data]
    #print(all_true_labels)
    # human_items = [item for item in test_data if item['label'] == 'human' and item.get('text')]
    # ai_items = [item for item in test_data if item['label'] == 'llm' and item.get('text')]
    # human_sample = random.sample(human_items, 450)
    # llm_sample = random.sample(ai_items, 450)

    # selected = human_sample + llm_sample
    # all_texts = [item['text'] for item in selected]
    # all_true_labels = [item['label'] for item in selected]

    # 1. 一次性完成所有特征的提取
    raw_feature_outputs = detector._precompute_and_extract_features_batch(all_texts)

    # 2. 将原始输出转换为最终的特征向量
    print("将原始输出转换为最终特征向量...")
    X_test = []

    def get_stats(data_list):
        if np.size(data_list) == 0: return 0.0, 0.0, 0.0, 0.0
        arr = np.array(data_list); mean = np.mean(arr); std = np.std(arr)
        q1 = np.percentile(arr, 25); q3 = np.percentile(arr, 75); return mean, std, q1, q3

    for feature_dict in tqdm(raw_feature_outputs, desc="  计算特征统计量"):
        final_feature_vector = []
        # for name in detector.feature_names: # 使用模型训练时确定的特征顺序
        #      detector_name = name.replace('_ratio_mean', '').replace('_ratio_std', '')
        #      human_log_probs, ai_log_probs = feature_dict.get(detector_name, ([], []))
        #      log_ratios = np.array(ai_log_probs) - np.array(human_log_probs) if human_log_probs and ai_log_probs else []
        #      mean, std, _, _ = get_stats(log_ratios)
        #      if name.endswith('_ratio_mean'):
        #         final_feature_vector.append(mean)
        #      elif name.endswith('_ratio_std'):
        #         final_feature_vector.append(std)
        precomputed_stats = {}
        for detector_name, raw_data in feature_dict.items():
            human_log_probs, ai_log_probs = raw_data

            # 计算 LLR 统计量
            log_ratios = np.array(ai_log_probs) - np.array(human_log_probs) if human_log_probs and ai_log_probs else np.array([])
            mean = np.mean(log_ratios) if log_ratios.size > 0 else 0.0

            # 将所有计算好的值存入缓存
            precomputed_stats[detector_name] = {
                'ratio_mean': mean,
            }
        for name in detector.feature_names:
            # 1. 解析出基础检测器名称
            # 这是一个更健壮的解析方法
            base_detector_name = next((det_name for det_name in detector.detectors.keys() if name.startswith(det_name)), None)

            if not base_detector_name:
                # 如果找不到对应的检测器，添加一个默认值并继续
                # 这种情况不应该发生，但这是一个安全的做法
                final_feature_vector.append(0.0)
                continue

            # 2. 从缓存中获取该检测器的所有统计量
            stats = precomputed_stats.get(base_detector_name, {})

            feature_suffix = name[len(base_detector_name)+1:] # 获取 '_ratio_mean' 等后缀
            value_to_add = stats.get(feature_suffix, 0.0) # 从stats字典中按键查找值
            final_feature_vector.append(value_to_add)
        X_test.append(final_feature_vector)

    # 3. 批量归一化和预测
    print("进行批量预测...")
    X_test_df = pd.DataFrame(X_test, columns=detector.feature_names)
    X_test_scaled = detector.scaler.transform(X_test_df)

    # predict_proba 返回一个 (n_samples, n_classes) 的数组
    # 我们需要找到 AI (LABEL_AI=0) 对应的列
    ai_class_index = list(detector.model.classes_).index(LABEL_AI)
    all_probs = detector.model.predict_proba(X_test_scaled)
    all_ai_probs = all_probs[:, ai_class_index]

    # 4. 整理结果并计算指标
    human_scores_for_ai_prob = []
    llm_scores_for_ai_prob = []
    for i, true_label in enumerate(all_true_labels):
        if true_label == 'human':
            human_scores_for_ai_prob.append(all_ai_probs[i])
        elif true_label == 'llm':
            llm_scores_for_ai_prob.append(all_ai_probs[i])

    roc_auc, thresh, conf, P, R, F1, ACC, tpr_at_fpr = get_roc_metrics(human_scores_for_ai_prob, llm_scores_for_ai_prob)

    results = {"roc_auc": roc_auc, "optimal_threshold": thresh, "conf_matrix": conf,
               "precision": P, "recall": R, "f1": F1, "accuracy": ACC, "tpr_at_fpr": tpr_at_fpr}

    print("  测试结果:")
    for key, val in results.items(): print(f"    {key}: {val}")

    db_name = os.path.basename(os.path.normpath(args.db_path))
    test_data_name = os.path.splitext(os.path.basename(test_file_path))[0]
    result_dir = os.path.join(args.output_dir, f"train_{db_name}_test_{test_data_name}")
    os.makedirs(result_dir, exist_ok=True)

    result_path = os.path.join(result_dir, "test_results.json")
    with open(result_path, 'w') as f: json.dump(results, f, indent=4)
    print(f"  结果已保存到: {result_path}")

    # 可视化
    y_test_labels = [LABEL_AI if label == 'llm' else LABEL_HUMAN for label in all_true_labels]
    visualize_feature_distribution_kde(detector.feature_names, np.array(X_test), np.array(y_test_labels), result_dir, mode="test")

def test_detector_task_time(args,test_file_path):
    """
    修改后的测试函数，用于计算和保存标准化指标。
    """
    print_title("步骤 3: 在数据集上测试")
    print(f"  加载模型: {args.model_path}")
    print(f"  测试数据: {test_file_path}")

    detector = AITextDetector(args.db_path, model_path=args.model_path, use_gpu=args.use_gpu,args=args)

    with open(test_file_path, 'r', encoding='utf-8') as f:
        test_data_all = json.load(f)

    #test_human_data = [item for item in test_data if item['label'] == 'human' and item.get("text")]
    #test_llm_data = [item for item in test_data if item['label'] == 'llm' and item.get("text")]
    # test_human_data = test_human_data[:1]
    # test_llm_data = test_llm_data[:0]
    # test_data = test_human_data + test_llm_data
    test_data_all = test_data_all[:]
    t_all = []
    for test_data in test_data_all:
        all_texts = [test_data['text']]
        #print(all_texts)
        all_true_labels = [test_data['label']]
        #print(all_true_labels)
        # human_items = [item for item in test_data if item['label'] == 'human' and item.get('text')]
        # ai_items = [item for item in test_data if item['label'] == 'llm' and item.get('text')]
        # human_sample = random.sample(human_items, 450)
        # llm_sample = random.sample(ai_items, 450)

        # selected = human_sample + llm_sample
        # all_texts = [item['text'] for item in selected]
        # all_true_labels = [item['label'] for item in selected]
        t0 = time.time()

        # 1. 一次性完成所有特征的提取
        raw_feature_outputs = detector._precompute_and_extract_features_batch(all_texts)

        # 2. 将原始输出转换为最终的特征向量
        print("将原始输出转换为最终特征向量...")
        X_test = []

        def get_stats(data_list):
            if np.size(data_list) == 0: return 0.0, 0.0, 0.0, 0.0
            arr = np.array(data_list); mean = np.mean(arr); std = np.std(arr)
            q1 = np.percentile(arr, 25); q3 = np.percentile(arr, 75); return mean, std, q1, q3

        for feature_dict in tqdm(raw_feature_outputs, desc="  计算特征统计量"):
            final_feature_vector = []
            # for name in detector.feature_names: # 使用模型训练时确定的特征顺序
            #      detector_name = name.replace('_ratio_mean', '').replace('_ratio_std', '')
            #      human_log_probs, ai_log_probs = feature_dict.get(detector_name, ([], []))
            #      log_ratios = np.array(ai_log_probs) - np.array(human_log_probs) if human_log_probs and ai_log_probs else []
            #      mean, std, _, _ = get_stats(log_ratios)
            #      if name.endswith('_ratio_mean'):
            #         final_feature_vector.append(mean)
            #      elif name.endswith('_ratio_std'):
            #         final_feature_vector.append(std)
            precomputed_stats = {}
            for detector_name, raw_data in feature_dict.items():
                human_log_probs, ai_log_probs = raw_data

                # 计算 LLR 统计量
                log_ratios = np.array(ai_log_probs) - np.array(human_log_probs) if human_log_probs and ai_log_probs else np.array([])
                mean = np.mean(log_ratios) if log_ratios.size > 0 else 0.0

                # 将所有计算好的值存入缓存
                precomputed_stats[detector_name] = {
                    'ratio_mean': mean,
                }
            for name in detector.feature_names:
                # 1. 解析出基础检测器名称
                # 这是一个更健壮的解析方法
                base_detector_name = next((det_name for det_name in detector.detectors.keys() if name.startswith(det_name)), None)

                if not base_detector_name:
                    # 如果找不到对应的检测器，添加一个默认值并继续
                    # 这种情况不应该发生，但这是一个安全的做法
                    final_feature_vector.append(0.0)
                    continue

                # 2. 从缓存中获取该检测器的所有统计量
                stats = precomputed_stats.get(base_detector_name, {})

                feature_suffix = name[len(base_detector_name)+1:] # 获取 '_ratio_mean' 等后缀
                value_to_add = stats.get(feature_suffix, 0.0) # 从stats字典中按键查找值
                final_feature_vector.append(value_to_add)
            X_test.append(final_feature_vector)

        # 3. 批量归一化和预测
        print("进行批量预测...")
        X_test_df = pd.DataFrame(X_test, columns=detector.feature_names)
        X_test_scaled = detector.scaler.transform(X_test_df)

        # predict_proba 返回一个 (n_samples, n_classes) 的数组
        # 我们需要找到 AI (LABEL_AI=0) 对应的列
        ai_class_index = list(detector.model.classes_).index(LABEL_AI)
        all_probs = detector.model.predict_proba(X_test_scaled)
        all_ai_probs = all_probs[:, ai_class_index]

        # 4. 整理结果并计算指标
        human_scores_for_ai_prob = []
        llm_scores_for_ai_prob = []
        for i, true_label in enumerate(all_true_labels):
            if true_label == 'human':
                human_scores_for_ai_prob.append(all_ai_probs[i])
            elif true_label == 'llm':
                llm_scores_for_ai_prob.append(all_ai_probs[i])
        t1 = time.time()
        t_all.append(t1 - t0)
        #print(f"!预测时间: {t1 - t0:.2f}s")
        # roc_auc, thresh, conf, P, R, F1, ACC, tpr_at_fpr = get_roc_metrics(human_scores_for_ai_prob, llm_scores_for_ai_prob)

        # results = {"roc_auc": roc_auc, "optimal_threshold": thresh, "conf_matrix": conf,
        #         "precision": P, "recall": R, "f1": F1, "accuracy": ACC, "tpr_at_fpr": tpr_at_fpr}

        # print("  测试结果:")
        # for key, val in results.items(): print(f"    {key}: {val}")

        # db_name = os.path.basename(os.path.normpath(args.db_path))
        # test_data_name = os.path.splitext(os.path.basename(test_file_path))[0]
        # result_dir = os.path.join(args.output_dir, f"train_{db_name}_test_{test_data_name}")
        # os.makedirs(result_dir, exist_ok=True)

        # result_path = os.path.join(result_dir, "test_results.json")
        # with open(result_path, 'w') as f: json.dump(results, f, indent=4)
        # print(f"  结果已保存到: {result_path}")

        # 可视化
        # y_test_labels = [LABEL_AI if label == 'llm' else LABEL_HUMAN for label in all_true_labels]
        # visualize_feature_distribution_kde(detector.feature_names, np.array(X_test), np.array(y_test_labels), result_dir, mode="test")
    print(f"  总预测时间: {sum(t_all):.2f}s")
    print(f"  平均预测时间: {sum(t_all) / len(t_all):.2f}s")

def run_domain_experiment(args):
    """
    为 domain_evaluation 任务设计的完整实验流程。
    """
    print_title(f"开始 Domain Evaluation 实验: {os.path.basename(args.train_data_path)}")

    # 1. 加载和分割数据
    with open(args.train_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    human_data = [item for item in data if item['label'] == 'human' and item.get("text")]
    ai_data = [item for item in data if item['label'] == 'llm' and item.get("text")]

    # 关键修改: 确保数据分割逻辑与 train_roberta.py 完全一致
    # 1. 定义分类器训练集 (等同于roberta的验证集)
    human_train_size = int(len(human_data) * 0.5)
    ai_train_size = int(len(ai_data) * 0.5)

    classifier_train_human = [item['text'] for item in human_data[:human_train_size]]
    db_build_human = [item['text'] for item in human_data[human_train_size:]]

    classifier_train_ai = [item['text'] for item in ai_data[:ai_train_size]]
    db_build_ai = [item['text'] for item in ai_data[ai_train_size:]]

    print(f"  总共: {len(human_data)} 人类, {len(ai_data)} AI")
    print(f"  数据库构建集 (50%): {len(db_build_human)} 人类, {len(db_build_ai)} AI")
    print(f"  分类器训练集 (50%): {len(classifier_train_human)} 人类, {len(classifier_train_ai)} AI")

    # 2. 建库
    build_databases_task(args, db_build_human, db_build_ai)

    # 3. 训练分类器
    train_classifier_task(args, classifier_train_human, classifier_train_ai)

    # 4. 在完整数据集上测试
    test_detector_task(args, test_file_path=args.test_data_path)

    print_title("实验完成")

def run_size_sweep_experiment(args):
    """
    对"建库集"按不同比例抽样，循环执行建库→训练→测试，记录：
    - total_build_text_len: 建库文本字符总长度
    - accuracy: 测试集准确率
    - build_time_sec: 建库耗时
    - test_time_sec: 测试耗时
    """
    print_title(f"开始 Size Sweep 实验: {os.path.basename(args.train_data_path)}")
    # 加载与划分数据（与 domain_exp 一致：50% 训练分类器，50% 建库）
    with open(args.train_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    with open(args.test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_human_data = [item for item in test_data if item['label'] == 'human' and item.get("text")]
    test_llm_data = [item for item in test_data if item['label'] == 'llm' and item.get("text")]
    test_human_data = test_human_data[:100]
    test_llm_data = test_llm_data[:100]
    test_data = test_human_data + test_llm_data
    test_total_len = sum(len(item.get('text', '').split()) for item in test_data if item.get('text'))

    print(f"  测试集样本数: {len(test_data)}, 测试总字符数: {test_total_len}")
    human_data = [item for item in data if item['label'] == 'human' and item.get("text")]
    ai_data = [item for item in data if item['label'] == 'llm' and item.get("text")]

    human_train_size = int(len(human_data) * 0.5)
    ai_train_size = int(len(ai_data) * 0.5)
    classifier_train_human = [item['text'] for item in human_data[:human_train_size]]
    classifier_train_ai = [item['text'] for item in ai_data[:ai_train_size]]
    db_build_human_all = [item['text'] for item in human_data[human_train_size:]]
    db_build_ai_all = [item['text'] for item in ai_data[ai_train_size:]]

    print(f"  分类器训练集 (50%): {len(classifier_train_human)} 人类, {len(classifier_train_ai)} AI")
    print(f"  可用于建库的样本 (50%): {len(db_build_human_all)} 人类, {len(db_build_ai_all)} AI")


    summary_path = os.path.join("/home/guorui/DetectRL/my/test_results", "size_sweep_summary.json")
    # 解析比例列表

    sweep_fracs = [40]
    # [5,10,20,50,100,200,500,1000,2000,3600]
    sweep_results = []
    rng = random.Random(42)

    # 为了稳定，预先打乱一份拷贝
    db_h = db_build_human_all[:]
    db_a = db_build_ai_all[:]
    rng.shuffle(db_h)
    rng.shuffle(db_a)

    for frac in sweep_fracs:
        #frac = max(0.0, min(1.0, float(frac)))
        n_h = int(len(db_h) * frac)
        n_a = int(len(db_a) * frac)
        sel_h = db_h[:frac]
        sel_a = db_a[:frac]
        classify_h = classifier_train_human[:frac]
        classify_a = classifier_train_ai[:frac]
        total_build_len = sum(len(t.split()) for t in (sel_h + sel_a))
        total_train_len = sum(len(t.split()) for t in (classify_h + classify_a))
        tag = f"f{int(frac)}"
        sub_db_dir = os.path.join(args.db_path, f"sweep_{tag}")
        sub_model_dir = os.path.join(os.path.dirname(args.model_path) or ".", f"sweep_{tag}")
        os.makedirs(sub_db_dir, exist_ok=True)
        os.makedirs(sub_model_dir, exist_ok=True)
        sub_model_path = os.path.join(sub_model_dir, os.path.basename(args.model_path))

        sub_args = copy.deepcopy(args)
        sub_args.db_path = sub_db_dir
        sub_args.model_path = sub_model_path

        print_title(f"[{tag}] 建库样本: {len(sel_h)} 人类, {len(sel_a)} AI; 总字符数: {total_build_len}")

        # 计时：建库
        t0 = time.time()
        build_databases_task(sub_args, sel_h, sel_a)
        build_time = time.time() - t0

        print_title(f"[{tag}] 开始训练分类器:{len(classify_h)} 人类, {len(classify_a)} AI")
        # 训练分类器（不计时）
        t1 = time.time()
        train_classifier_task(sub_args, classify_h, classify_a)
        train_time = time.time() - t1
        print(f"  分类器训练时间: {train_time:.2f}s")

        # 计时：测试
        t2 = time.time()
        test_detector_task(sub_args, test_file_path=args.test_data_path)
        test_time = time.time() - t2

        # 读取测试结果准确率
        db_name = os.path.basename(os.path.normpath(sub_args.db_path))
        test_data_name = os.path.splitext(os.path.basename(args.test_data_path))[0]
        result_dir = os.path.join("test_results", f"train_{db_name}_test_{test_data_name}")
        result_path = os.path.join(result_dir, "test_results.json")
        auc = None
        try:
            with open(result_path, 'r') as f:
                res = json.load(f)
            auc = res.get('roc_auc', None)
        except Exception as e:
            print(f"警告: 无法读取测试结果 {result_path}: {e}")

        print(f"[{tag}] 建库总字符数={total_build_len}, 训练总字符数={total_train_len}, 测试总字符数={test_total_len}, auc={auc}, 建库时间={build_time:.2f}s, 训练时间={train_time:.2f}s, 测试时间={test_time:.2f}s")

        sweep_results.append({
            "frac": frac,
            "n_build_human": len(sel_h),
            "n_build_ai": len(sel_a),
            "n_classify_human": len(classify_h),
            "n_classify_ai": len(classify_a),
            "total_build_text_len": total_build_len,
            "total_train_text_len": total_train_len,
            "total_test_text_len": test_total_len,
            "build_time_sec": build_time,
            "train_time_sec": train_time,
            "test_time_sec": test_time,
            "auc": auc,
            "result_dir": result_dir
        })
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(sweep_results, f, ensure_ascii=False, indent=2)


    # 保存汇总
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(sweep_results, f, ensure_ascii=False, indent=2)
    print(f"\n汇总结果已保存: {summary_path}")


# --- 主执行流程 ---
if __name__ == "__main__":
    # ensure_nltk_resources()
    # ensure_spacy_model()
    parser = argparse.ArgumentParser(description='AI文本检测器 - 构建、训练、测试与实验')
    # 模式选择
    parser.add_argument('--mode', type=str, required=True, choices=['build', 'train', 'test', 'domain_exp','size_sweep','explain'], help='选择运行模式')
    # 通用参数
    parser.add_argument('--db_path', type=str, default="my_dbs/", help='数据库保存/加载目录')
    parser.add_argument('--model_path', type=str, default="my_models/rf_model.joblib", help='分类器模型保存/加载路径')
    parser.add_argument('--use_gpu', type=bool, default=True, help='如果可用，使用GPU (主要用于kNN-LM)')

    # 'domain_exp' 和 'train' 模式所需参数
    parser.add_argument('--train_data_path', type=str, help='用于训练/实验的JSON数据文件路径')

    # 'test' 模式所需参数
    parser.add_argument('--test_data_path', type=str, help='用于测试的JSON数据文件路径')

    # 数据库构建参数
    parser.add_argument('--min_vocab_freq', type=int, default=2, help='词汇表最小词频')
    parser.add_argument('--build_ngram',action='store_false', help='构建N-gram数据库')
    parser.add_argument('--ngram_n', type=int, default=5, help='N-gram的N值')
    parser.add_argument('--ngram_smooth', type=float, default=1e-6, help='N-gram平滑因子')

    parser.add_argument('--build_cbow', type=bool, default=False, help='构建CBOW数据库')
    parser.add_argument('--cbow_window_left', type=int, default=4, help='CBOW左窗口')
    parser.add_argument('--cbow_window_right', type=int, default=4, help='CBOW右窗口')

    parser.add_argument('--build_skipgram', type=bool, default=False, help='构建Skip-gram数据库')
    parser.add_argument('--skipgram_window_size', type=int, default=5, help='Skip-gram窗口大小')

    parser.add_argument('--build_knnlm', action="store_false", help='构建kNN-LM数据库')
    parser.add_argument('--knn_lm_context_len', type=int, default=4, help='kNN-LM上下文词数')
    parser.add_argument('--knn_lm_target_len', type=int, default=2, help='kNN-LM目标词数')
    parser.add_argument('--knn_lm_pca_dim', type=int, default=256, help='kNN-LM PCA降维后的维度')
    parser.add_argument('--knn_lm_ivfpq_m', type=int, default=16, help='kNN-LM Faiss IVFPQ的m值 (维度需为其整数倍)')

    # 在 main 函数的 parser.add_argument 部分添加：
    parser.add_argument('--build_word_ngram', type=bool, default=False, help='构建词级别N-gram数据库')
    parser.add_argument('--word_ngram_n', type=int, default=4, help='词级别N-gram的N值')

    parser.add_argument('--build_pos_ngram', action='store_false', help='构建词性(POS)N-gram数据库')
    parser.add_argument('--pos_ngram_n', type=int, default=5, help='词性(POS)N-gram的N值')
    parser.add_argument('--build_dep_ngram', action='store_false', help='构建依存关系N-gram数据库')
    parser.add_argument('--dep_ngram_n', type=int, default=5, help='依存关系N-gram的N值')
    parser.add_argument('--sweep_fracs', type=str, default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0', help='抽样比例列表')
    parser.add_argument('--output_dir', type=str, default="test_results", help='输出文件夹路径')
    args = parser.parse_args()

    if args.mode == 'domain_exp':
        if not args.train_data_path:
            parser.error("--train_data_path is required for mode 'domain_exp'")
        run_domain_experiment(args)

    elif args.mode == 'build':
        if not args.train_data_path:
            parser.error("--train_data_path is required for mode 'build'")
        with open(args.train_data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        human_data = [item for item in data if item['label'] == 'human' and item.get("text")]
        ai_data = [item for item in data if item['label'] == 'llm' and item.get("text")]

        human_train_size = int(len(human_data) * 0.5)
        ai_train_size = int(len(ai_data) * 0.5)

        classifier_train_human = [item['text'] for item in human_data[:human_train_size]]
        db_build_human = [item['text'] for item in human_data[human_train_size:]]

        classifier_train_ai = [item['text'] for item in ai_data[:ai_train_size]]
        db_build_ai = [item['text'] for item in ai_data[ai_train_size:]]
        build_databases_task(args, db_build_human, db_build_ai)


    elif args.mode == 'train':
        if not args.train_data_path:
            parser.error("--train_data_path is required for mode 'train'")
        with open(args.train_data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        human_data = [item for item in data if item['label'] == 'human' and item.get("text")]
        ai_data = [item for item in data if item['label'] == 'llm' and item.get("text")]

        human_train_size = int(len(human_data) * 0.5)
        ai_train_size = int(len(ai_data) * 0.5)

        classifier_train_human = [item['text'] for item in human_data[:human_train_size]]
        db_build_human = [item['text'] for item in human_data[human_train_size:]]

        classifier_train_ai = [item['text'] for item in ai_data[:ai_train_size]]
        db_build_ai = [item['text'] for item in ai_data[ai_train_size:]]
        train_classifier_task(args, classifier_train_human, classifier_train_ai)
        test_detector_task(args, test_file_path=args.test_data_path)

    elif args.mode == 'test':
        # 注意: 'test' 模式现在使用 'train_data_path' 作为测试文件以匹配 'domain_exp' 的逻辑
        # 如果需要独立测试，可以修改这里使用 'test_data_path'
        if not args.test_data_path:
            parser.error("--test_data_path is required for mode 'test'")
        test_detector_task(args, test_file_path=args.test_data_path)


    elif args.mode == 'size_sweep':
        if not args.train_data_path:
            parser.error("--train_data_path is required for mode 'size_sweep'")
        if not args.test_data_path:
            parser.error("--test_data_path is required for mode 'size_sweep'")
        run_size_sweep_experiment(args)

    elif args.mode == 'explain':
        # text = "This study investigates the redshift phenomenon and its implications on the geometrical aspect of photons. Redshift refers to the observed shift in the wavelength of light emitted by celestial objects moving away from the observer. The effect arises due to the expansion of the universe, causing the stretching of light waves as they travel through space.In this research, we examine the relationship between redshift and the geometrical properties of photons. A thorough analysis of theoretical frameworks, including general relativity and cosmology, is undertaken to understand the mechanisms behind redshift. We explore how the expansion of space affects the propagation of photons and the resulting observed redshift.The study also delves into the cosmological implications of redshift. By studying the redshift of distant galaxies and other celestial objects, we gain insights into the expansion rate of the universe and its geometry. This information contributes to our understanding of the large-scale structure of the cosmos and the nature of dark energy.Additionally, we investigate the impact of redshift on cosmological distance measurements. Redshift serves as a crucial tool for estimating the distances to remote objects, and understanding its geometrical aspect is essential for accurate cosmological calculations. We explore various methodologies and techniques employed in measuring redshift and their dependencies on photon geometry.Furthermore, we discuss the observational evidence supporting redshift and examine its consistency with theoretical predictions. We analyze data from astronomical surveys and observations to validate the redshift phenomenon and its relationship with the geometrical aspects of photons. The implications of these findings on our comprehension of the universe's evolution and geometry are thoroughly discussed.Overall, this research contributes to the understanding of redshift as a fundamental aspect of astrophysics and cosmology."
        #text = "Deep in the vast reaches of the cosmos, a group of curious extraterrestrial beings embarked on a mission to study the enigmatic planet known as Earth. Armed with advanced technology, they observed the peculiar behaviors of the planet's dominant species, humans. After meticulous analysis, the aliens made a startling revelation: humans worshipped a deity they believed to be a god, and that god was a clock. The aliens observed how humans meticulously organized their lives around the concept of time. From waking up to going to bed, from meetings to meals, every aspect of their existence revolved around the ticking hands of the clock. They marveled at the humans' fascination and dedication to this temporal deity.Intrigued, the extraterrestrial scholars delved deeper into the complex human belief system surrounding the clock god. They discovered that humans held rituals to honor this divine timekeeper, such as gathering together in large numbers to celebrate the turning of the year and the changing of seasons.The aliens observed humans engaging in a frantic quest to acquire more time, as if it were a tangible currency. The concept of \"time is money\" resonated strongly with them, as they observed humans constantly striving to maximize their efficiency and productivity. Puzzled by this devotion, the extraterrestrials began to question whether time itself held a higher significance beyond mere measurement. They wondered if humans believed that the clock possessed mystical powers, granting them control over their lives and the world around them.To further understand this belief, the aliens disguised themselves as humans and immersed themselves in the human world. They found themselves captivated by the hypnotic ticking of clocks in homes, offices, and public spaces, witnessing humans structuring their actions and emotions around every tick and tock."
        #text =  "This study presents a comprehensive panchromatic analysis of the globular cluster NGC 1904, with a specific focus on its blue straggler population. NGC 1904 is known as a dense and ancient cluster residing in the Milky Way galaxy, making it an ideal candidate for investigating stellar evolution and dynamical processes. We combine multi-wavelength photometric and spectroscopic data obtained from ground-based and space-based observatories to probe the properties and origins of blue stragglers within NGC 1904. Our analysis reveals a significant population of blue stragglers in the cluster, characterized by stars with higher luminosity and bluer color than the main sequence turnoff. We further investigate the spatial distribution of blue stragglers and find evidence for mass segregation effects, indicating that these stars might have preferentially formed through stellar collisions or binary interactions. Additionally, we explore the correlation between the number of blue stragglers and the cluster's structural parameters, such as its age, metallicity, and core density, shedding light on the interplay between stellar dynamics and cluster properties. Overall, this study provides valuable insights into the formation mechanisms and dynamical processes governing the blue straggler population within NGC 1904, contributing to our understanding of stellar evolution in globular clusters."
        text = "This article investigates the reliability of determining the direction of incident neutrinos in fully contained and partially contained events attributed to quasi-elastic scattering (QEL) in the Super-Kamiokande detector. The Super-Kamiokande is a water Cherenkov detector located in Japan and is designed to detect neutrinos from various astrophysical sources. By analyzing the data obtained from the detector, we assess the accuracy and precision in reconstructing the direction of neutrino interactions. Specifically, we focus on QEL interactions, which are characterized by their distinct signature in the detector. We employ sophisticated reconstruction algorithms and statistical techniques to evaluate the performance of direction reconstruction in both fully contained and partially contained events. Our results demonstrate the reliability of the methodology, providing valuable insights into the accuracy of neutrino direction determination in different types of events and enhancing our understanding of neutrino properties and interactions. These findings contribute to the field of neutrino astronomy and have implications for the detection and characterization of astrophysical neutrino sources."


        # text= "Once upon a time, in a bustling city, a young artist named Alex embarked on a unique journey of self-discovery through art. Alex, known for their vibrant and expressive paintings, sought to explore the intricate web of human emotions by creating a \"Character Feelings Chart.\" This chart would serve as a visual representation of the myriad emotions that shape our lives.As Alex delved into the project, they experimented with various mediums and techniques, pouring their heart and soul into each brushstroke. Each character depicted on the chart embodied a distinct emotion, from joy and love to sadness and anger. Through their art, Alex aimed to capture the nuances of these emotions and evoke a deep connection with the viewer.As Alex's \"Character Feelings Chart\" began to take shape, it became a captivating tapestry of colors and emotions. People from all walks of life flocked to witness this unique artwork, finding solace and understanding in the authenticity of Alex's portrayal. The chart became a testament to the power of art in capturing the complexities of the human experience."
        # text = "This article investigates the reliability of determining the direction of incident neutrinos in fully contained and partially contained events attributed to quasi-elastic scattering (QEL) in the Super-Kamiokande detector. The Super-Kamiokande is a water Cherenkov detector located in Japan and is designed to detect neutrinos from various astrophysical sources. By analyzing the data obtained from the detector, we assess the accuracy and precision in reconstructing the direction of neutrino interactions. Specifically, we focus on QEL interactions, which are characterized by their distinct signature in the detector. We employ sophisticated reconstruction algorithms and statistical techniques to evaluate the performance of direction reconstruction in both fully contained and partially contained events. Our results demonstrate the reliability of the methodology, providing valuable insights into the accuracy of neutrino direction determination in different types of events and enhancing our understanding of neutrino properties and interactions. These findings contribute to the field of neutrino astronomy and have implications for the detection and characterization of astrophysical neutrino sources."
        #text = "This study investigates the low-temperature behavior of heterogeneous glass-forming liquids and their connection to anomalous diffusion and stretched exponentials. Glass-forming liquids exhibit a complex dynamic behavior characterized by non-exponential relaxation processes, often described by stretched exponentials. The presence of structural heterogeneity in these liquids adds to the complexity of their relaxation dynamics. By employing molecular dynamics simulations and analyzing the mean-square displacement, we unravel the relationship between the anomalous diffusion and the stretched exponentials observed in heterogeneous glass-forming liquids at low temperatures. Our findings demonstrate that the degree of heterogeneity significantly influences the anomalous diffusion behavior, with more heterogeneous systems displaying enhanced subdiffusive dynamics. Furthermore, we establish a connection between the stretching parameter of the relaxation process and the structural heterogeneity, shedding light on the intricate interplay between local structure and dynamics in glass-forming liquids at low temperatures."
        detector = AITextDetector(db_dir=args.db_path, model_path=args.model_path, use_gpu=args.use_gpu, args=args)
        out_path = detector.explain(text)
    else:
        print(f"错误: 未知的模式 '{args.mode}'")
